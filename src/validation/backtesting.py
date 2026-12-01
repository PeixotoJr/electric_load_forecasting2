"""Rolling-origin backtesting (expanding or rolling window), multi-horizon.

For each period (validation, test), series and origin:
1. ``history = data.history(origin)`` — only information before the origin.
2. Each model is fitted once on that history and asked for ``max(horizons)`` hours.
3. Weather for the horizon is provided under each configured mode
   (``oracle`` = observed, retrospective only; ``climatology`` = available at
   the origin). Models that ignore weather are predicted once and labeled for
   both modes.
4. Metrics are computed on cumulative horizons (steps 1..H for each H).

Random splits are never used.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from src.config import Settings
from src.features.engineering import SeriesData
from src.features.weather import weather_scenario
from src.models import make_model
from src.models.base import LeakageError
from src.utils.date_utils import future_index
from src.utils.logging_utils import get_logger
from src.validation.metrics import compute_metrics, grouped_metrics

log = get_logger("validation.backtesting")


def make_origins(start: str, end: str, n: int, hour: int = 0) -> list[pd.Timestamp]:
    """``n`` origins evenly spaced between ``start`` and ``end`` (at ``hour``:00)."""
    pts = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), periods=max(n, 1))
    return sorted({p.normalize() + pd.Timedelta(hours=hour) for p in pts})


def _window(history: SeriesData, cfg: dict[str, Any]) -> SeriesData:
    bcfg = cfg["backtesting"]
    if bcfg.get("window", "expanding") != "rolling":
        return history
    start = history.load.index.max() - pd.Timedelta(hours=int(bcfg["rolling_window_hours"]) - 1)
    return replace(history, load=history.load.loc[start:], weather=history.weather.loc[start - pd.Timedelta(hours=48) :])


def run_backtest(
    s: Settings,
    data: dict[str, SeriesData],
    period: str,
    series: list[str],
    models: list[str],
) -> pd.DataFrame:
    """Run one backtest period; return long predictions with truth and metadata."""
    bcfg = s["backtesting"]
    pcfg = bcfg["periods"][period]
    horizons = [int(h) for h in bcfg["horizons_hours"]]
    H = max(horizons)
    origins = make_origins(pcfg["start"], pcfg["end"], pcfg["n_origins"], bcfg.get("origin_hour", 0))
    modes = bcfg["weather_modes"]
    cache: dict[str, Any] = {}
    rows = []
    for sid in series:
        d = data[sid]
        for origin in origins:
            if origin + pd.Timedelta(hours=H - 1) > d.load.index.max():
                log.warning("origin %s + %d h exceeds data for %s; skipped", origin, H, sid)
                continue
            hist = _window(d.history(origin), s.raw)
            if hist.load.index.max() >= origin or hist.weather.index.max() >= origin:
                raise LeakageError(f"history for {sid} reaches {hist.load.index.max()} >= origin {origin}")
            fidx = future_index(origin, H)
            truth = d.load.reindex(fidx)
            scen = {m: weather_scenario(d.weather, origin, fidx, m) for m in modes}
            for name in models:
                t0 = time.perf_counter()
                try:
                    model = make_model(name, s.raw, sid, cache).fit(hist, horizons)
                except Exception as err:  # noqa: BLE001 - one failing model must not stop the backtest
                    log.error("%s fit failed for %s @ %s: %s", name, sid, origin, err)
                    continue
                fit_s = time.perf_counter() - t0
                preds = {}
                for mode in modes:
                    if not model.uses_weather and preds:
                        preds[mode] = next(iter(preds.values()))
                        continue
                    preds[mode] = model.predict(fidx, scen[mode])
                for mode, p in preds.items():
                    rows.append(
                        pd.DataFrame(
                            {
                                "period": period,
                                "series": sid,
                                "model": name,
                                "weather_mode": mode,
                                "origin": origin,
                                "timestamp": fidx,
                                "horizon_h": np.arange(1, H + 1),
                                "y_true": truth.to_numpy(),
                                "yhat": p["yhat"].to_numpy(),
                                "yhat_lower": p["yhat_lower"].to_numpy(),
                                "yhat_upper": p["yhat_upper"].to_numpy(),
                                "temp_observed": d.weather["temp"].reindex(fidx).to_numpy(),
                                "temp_used": scen[mode]["temp"].to_numpy() if model.uses_weather else np.nan,
                                "fit_seconds": fit_s,
                            }
                        )
                    )
                log.info("%-6s %-10s %-16s origin %s fit %.1fs", period, sid, name, origin.date(), fit_s)
    if not rows:
        raise RuntimeError(f"backtest period {period} produced no predictions")
    return pd.concat(rows, ignore_index=True)


def cumulative_horizon_metrics(bt: pd.DataFrame, horizons: list[int], extra_by: list[str] | None = None) -> pd.DataFrame:
    """Metrics for steps 1..H, for each H, by period/series/model/weather_mode (+ extra_by)."""
    by = ["period", "series", "model", "weather_mode"] + (extra_by or [])
    frames = []
    for h in sorted(horizons):
        m = grouped_metrics(bt[bt["horizon_h"] <= h], by)
        m.insert(len(by), "horizon_h", h)
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def detailed_metrics(
    bt: pd.DataFrame, data: dict[str, SeriesData], train_end: pd.Timestamp, holiday_states: dict[str, list[str]]
) -> dict[str, pd.DataFrame]:
    """Metrics by origin, month, hour, weekday, weekend, holiday and extreme heat."""
    from src.preprocessing.time_features import holiday_flags

    d = bt.copy()
    d["month"] = d["timestamp"].dt.month
    d["hour"] = d["timestamp"].dt.hour
    d["dow"] = d["timestamp"].dt.dayofweek
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["is_holiday"] = 0
    d["extreme_heat"] = 0
    for sid, g in d.groupby("series"):
        _, reg = holiday_flags(pd.DatetimeIndex(g["timestamp"]), holiday_states.get(sid, []))
        d.loc[g.index, "is_holiday"] = reg
        thr = data[sid].weather["temp"].loc[:train_end].quantile(0.95)
        d.loc[g.index, "extreme_heat"] = (g["temp_observed"] > thr).astype(int)
    base = ["period", "series", "model", "weather_mode"]
    return {
        "by_origin": grouped_metrics(d, base + ["origin"]),
        "by_month": grouped_metrics(d, base + ["month"]),
        "by_hour": grouped_metrics(d, base + ["hour"]),
        "by_dow": grouped_metrics(d, base + ["dow"]),
        "by_weekend": grouped_metrics(d, base + ["is_weekend"]),
        "by_holiday": grouped_metrics(d, base + ["is_holiday"]),
        "by_extreme_heat": grouped_metrics(d, base + ["extreme_heat"]),
    }


def aggregated_vs_direct(bt: pd.DataFrame, components: list[str], national: str = "BRA") -> pd.DataFrame:
    """Compare direct national forecasts with the sum of regional forecasts (same model, origin, mode)."""
    key = ["period", "model", "weather_mode", "origin", "timestamp", "horizon_h"]
    reg = bt[bt["series"].isin(components)]
    counts = reg.groupby(key)["series"].nunique()
    agg = reg.groupby(key)[["y_true", "yhat"]].sum()
    agg = agg[counts.reindex(agg.index) == len(components)].reset_index()
    direct = bt[bt["series"] == national][key + ["y_true", "yhat"]]
    m = agg.merge(direct, on=key, suffixes=("_agg", "_direct"))
    rows = []
    for (period, model, mode), g in m.groupby(["period", "model", "weather_mode"]):
        a = compute_metrics(g.rename(columns={"y_true_direct": "y_true", "yhat_agg": "yhat"})[["y_true", "yhat"]])
        b = compute_metrics(g.rename(columns={"y_true_direct": "y_true", "yhat_direct": "yhat"})[["y_true", "yhat"]])
        rows.append(
            {
                "period": period,
                "model": model,
                "weather_mode": mode,
                "WAPE_aggregated": a.get("WAPE"),
                "WAPE_direct": b.get("WAPE"),
                "RMSE_aggregated": a.get("RMSE"),
                "RMSE_direct": b.get("RMSE"),
                "truth_additivity_max_abs_diff": float((g["y_true_agg"] - g["y_true_direct"]).abs().max()),
            }
        )
    return pd.DataFrame(rows)


__all__ = ["run_backtest", "cumulative_horizon_metrics", "detailed_metrics", "aggregated_vs_direct", "make_origins", "compute_metrics"]
