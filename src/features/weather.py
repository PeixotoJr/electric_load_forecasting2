"""Weather inputs for the forecast horizon.

Three modes, always labeled in outputs:

- ``oracle``: observed weather for the forecast period. Valid only for
  *retrospective, conditional* evaluation ("what if the weather forecast had
  been perfect"). Never used operationally.
- ``climatology``: what is knowable at the origin without a numerical weather
  forecast: the hour-by-week-of-year climatology of history before the origin,
  plus the latest observed anomaly decaying exponentially (``tau`` hours).
- ``file``: an external weather forecast (e.g. NWP) supplied as CSV with
  columns ``timestamp, zone, <variables>``; must have been issued before the
  origin (the caller is responsible for supplying vintage-correct data).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_VARS = ["temp", "temp_max", "temp_min", "rh", "wind", "precip", "pressure", "temp_std", "temp_station_max", "temp_station_min"]


def climatology(history: pd.DataFrame, index: pd.DatetimeIndex, cols: list[str] | None = None) -> pd.DataFrame:
    """Mean of ``history`` by (week-of-year bin, hour), with (month, hour) and (hour) fallbacks."""
    cols = cols or [c for c in history.columns if c in BASE_VARS]
    h = history[cols]
    hk = pd.DataFrame({"wk": history.index.dayofyear // 7, "mo": history.index.month, "hr": history.index.hour}, index=history.index)
    by_wk = h.groupby([hk["wk"], hk["hr"]]).mean()
    by_mo = h.groupby([hk["mo"], hk["hr"]]).mean()
    by_hr = h.groupby(hk["hr"]).mean()
    keys_wk = pd.MultiIndex.from_arrays([index.dayofyear // 7, index.hour])
    keys_mo = pd.MultiIndex.from_arrays([index.month, index.hour])
    out = by_wk.reindex(keys_wk).set_axis(index)
    out = out.fillna(by_mo.reindex(keys_mo).set_axis(index))
    out = out.fillna(by_hr.reindex(index.hour).set_axis(index))
    return out


def impute_with_climatology(df: pd.DataFrame, reference_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Fill remaining NaN with climatology estimated on data up to ``reference_end`` only."""
    cols = [c for c in df.columns if c in BASE_VARS]
    mask = df[cols].isna().any(axis=1)
    if not mask.any():
        return df, mask.astype(int)
    clim = climatology(df.loc[:reference_end], df.index[mask], cols)
    out = df.copy()
    out.loc[mask, cols] = out.loc[mask, cols].fillna(clim)
    return out, mask.astype(int)


def weather_scenario(
    observed: pd.DataFrame,
    origin: pd.Timestamp,
    future_idx: pd.DatetimeIndex,
    mode: str,
    tau_hours: float = 72.0,
    forecast_file: Path | None = None,
    zone: str | None = None,
) -> pd.DataFrame:
    """Weather for ``future_idx`` under the chosen information set."""
    cols = [c for c in observed.columns if c in BASE_VARS]
    if mode == "oracle":
        fut = observed.reindex(future_idx)[cols]
        if fut.isna().all(axis=None):
            raise ValueError("oracle weather requested but no observations exist for the horizon")
        return fut.fillna(climatology(observed.loc[: origin - pd.Timedelta(hours=1)], future_idx, cols))
    hist = observed.loc[: origin - pd.Timedelta(hours=1), cols]
    if mode == "climatology":
        clim = climatology(hist, future_idx, cols)
        recent = hist.iloc[-24:]
        anomaly = (recent - climatology(hist, recent.index, cols)).mean()
        lead = (future_idx - origin) / pd.Timedelta(hours=1) + 1
        decay = np.exp(-np.asarray(lead, dtype=float) / tau_hours)[:, None]
        return clim + decay * anomaly.reindex(cols).fillna(0).to_numpy()[None, :]
    if mode == "file":
        if forecast_file is None or not Path(forecast_file).exists():
            raise FileNotFoundError("weather_mode=file requires forecast.weather_forecast_file")
        fc = pd.read_csv(forecast_file, parse_dates=["timestamp"])
        if zone is not None and "zone" in fc:
            fc = fc[fc["zone"] == zone]
        fc = fc.set_index("timestamp").reindex(future_idx)
        fill = climatology(hist, future_idx, cols)
        return fc.reindex(columns=cols).fillna(fill)
    raise ValueError(f"unknown weather mode {mode}")
