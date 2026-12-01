"""Leakage-safe feature construction.

Every feature is computed on a **complete hourly index** (so ``shift(k)`` is a
shift of k hours, not k rows) and load-derived features are restricted to
lags ``>= min_lag``. With ``min_lag = H`` a model forecasting up to ``H``
hours ahead only sees load observed before the forecast origin.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.time_features import calendar_features
from src.utils.date_utils import hourly_index


@dataclass
class SeriesData:
    """Everything known about one modeled series."""

    series_id: str
    load: pd.Series
    weather: pd.DataFrame
    holiday_states: list[str]
    ibc: pd.Series | None = None  # monthly raw values, index = month start
    ibc_lag_months: int = 2

    def history(self, origin: pd.Timestamp) -> SeriesData:
        """Information set strictly before ``origin``."""
        cut = pd.Timestamp(origin) - pd.Timedelta(hours=1)
        ibc = None
        if self.ibc is not None:
            published = self.ibc.index + pd.DateOffset(months=self.ibc_lag_months)
            ibc = self.ibc[published <= pd.Timestamp(origin)]
        return replace(self, load=self.load.loc[:cut], weather=self.weather.loc[:cut], ibc=ibc)

    @property
    def end(self) -> pd.Timestamp:
        return self.load.dropna().index.max()


def weather_features(w: pd.DataFrame, fcfg: dict[str, Any]) -> pd.DataFrame:
    """Derived weather features (input frame must be hourly and contiguous)."""
    t = w["temp"]
    out = pd.DataFrame(index=w.index)
    out["temp"] = t
    out["temp_sq"] = t**2
    out["cdd"] = (t - fcfg["cdd_base_c"]).clip(lower=0)
    out["hdd"] = (fcfg["hdd_base_c"] - t).clip(lower=0)
    for k in fcfg["temp_lags"]:
        out[f"temp_lag_{k}"] = t.shift(k)
    for h in fcfg["temp_rolling_hours"]:
        out[f"temp_roll_{h}h"] = t.rolling(h, min_periods=1).mean()
    day = t.index.normalize()
    out["temp_daily_max"] = t.groupby(day).transform("max")
    out["temp_daily_min"] = t.groupby(day).transform("min")
    for v in ("temp_max", "temp_min", "rh", "wind", "precip", "pressure", "temp_std", "temp_station_max"):
        if v in w:
            out[v] = w[v]
    return out


def economic_features(index: pd.DatetimeIndex, ibc: pd.Series | None, lag_months: int) -> pd.DataFrame:
    """IBC-Br known at each hour: value of month ``m - lag`` (forward-filled beyond the last release)."""
    out = pd.DataFrame(index=index)
    if ibc is None or ibc.empty:
        return out
    shifted = ibc.copy()
    shifted.index = shifted.index + pd.DateOffset(months=lag_months)
    yoy = ibc.pct_change(12)
    yoy.index = yoy.index + pd.DateOffset(months=lag_months)
    months = index.to_period("M").to_timestamp()
    full = pd.date_range(min(shifted.index.min(), months.min()), max(shifted.index.max(), months.max()), freq="MS")
    out["ibc_br"] = shifted.reindex(full).ffill().reindex(months).to_numpy()
    out["ibc_br_yoy"] = yoy.reindex(full).ffill().reindex(months).to_numpy()
    return out


def load_features(load: pd.Series, index: pd.DatetimeIndex, lags: list[int], windows: list[int], min_lag: int) -> pd.DataFrame:
    """Lag and rolling features using only load at least ``min_lag`` hours old."""
    full_idx = hourly_index(min(load.index.min(), index.min()), max(load.index.max(), index.max()))
    s = load.reindex(full_idx)
    out = pd.DataFrame(index=full_idx)
    for k in lags:
        if k >= min_lag:
            out[f"load_lag_{k}"] = s.shift(k)
    base = s.shift(min_lag)
    for w in windows:
        r = base.rolling(w, min_periods=max(1, w // 2))
        out[f"load_roll{w}_mean"] = r.mean()
        out[f"load_roll{w}_std"] = r.std()
        out[f"load_roll{w}_max"] = r.max()
        out[f"load_roll{w}_min"] = r.min()
    return out.reindex(index)


def build_design(
    data: SeriesData,
    index: pd.DatetimeIndex,
    weather: pd.DataFrame,
    cfg: dict[str, Any],
    min_lag: int | None = 1,
) -> pd.DataFrame:
    """Full design matrix for ``index``.

    ``weather`` must cover ``index`` and enough prior hours for weather lags
    (callers pass history + scenario concatenated). ``min_lag=None`` skips
    load features (for models that handle autocorrelation internally).
    """
    fcfg = cfg["features"]
    pad = max(fcfg["temp_lags"] + fcfg["temp_rolling_hours"] + [24])
    w_idx = hourly_index(index.min() - pd.Timedelta(hours=pad), index.max())
    w = weather.reindex(w_idx)
    wf = weather_features(w, fcfg).reindex(index)
    cal = calendar_features(index, data.holiday_states, cfg["models"]["sarimax"].get("fourier_week_order", 3))
    parts = [cal.drop(columns=["season"]), wf]
    if fcfg.get("economic", {}).get("enabled", True):
        parts.append(economic_features(index, data.ibc, data.ibc_lag_months))
    if min_lag is not None:
        parts.append(load_features(data.load, index, fcfg["load_lags"], fcfg["rolling_windows"], min_lag))
    X = pd.concat(parts, axis=1)
    afternoon = ((X["hour"] >= 12) & (X["hour"] <= 18)).astype(int)
    X["cdd_x_afternoon"] = X["cdd"] * afternoon
    X["cdd_x_working_day"] = X["cdd"] * X["is_working_day"]
    X["temp_x_weekend"] = X["temp"] * X["is_weekend"]
    X["hdd_x_evening"] = X["hdd"] * ((X["hour"] >= 18) & (X["hour"] <= 22)).astype(int)
    return X


def feature_frame(data: SeriesData, cfg: dict[str, Any]) -> pd.DataFrame:
    """Historical design (all lags, min_lag=1) plus target, for the features data layer."""
    idx = data.load.index
    X = build_design(data, idx, data.weather, cfg, min_lag=1)
    X.insert(0, "load", data.load.reindex(idx))
    return X


def temperature_response(data: SeriesData, bins: np.ndarray | None = None) -> pd.DataFrame:
    """Mean load by temperature bin (used to compare load-temperature relationships across regions)."""
    bins = bins if bins is not None else np.arange(0, 42, 2)
    df = pd.DataFrame({"temp": data.weather["temp"].reindex(data.load.index), "load": data.load}).dropna()
    df["bin"] = pd.cut(df["temp"], bins)
    g = df.groupby("bin", observed=True)["load"].agg(["mean", "count"]).reset_index()
    g["temp_mid"] = g["bin"].apply(lambda b: b.mid).astype(float)
    g["load_index"] = g["mean"] / df["load"].mean()
    return g[["temp_mid", "mean", "count", "load_index"]]
