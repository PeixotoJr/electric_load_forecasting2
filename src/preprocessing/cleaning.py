"""Time-series cleaning: index validation, duplicates, invalid values,
outliers and *limited* interpolation.

Design choices (documented in the leakage audit):
- Outlier detection combines a trailing seasonal robust z-score with a
  spike (second-difference) test, so holidays and heat waves are kept and
  only short recording errors are removed.
- Interpolation fills only interior gaps no longer than ``max_gap`` hours.
  Longer gaps stay missing and are reported (the original notebook
  interpolated gaps of any length and back/forward-filled the edges).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.date_utils import hourly_index
from src.utils.logging_utils import get_logger

log = get_logger("preprocessing.cleaning")


def validate_hourly_index(ts: pd.Series | pd.DatetimeIndex) -> dict[str, Any]:
    """Summarize an hourly timestamp column: duplicates, gaps, irregular steps."""
    idx = pd.DatetimeIndex(ts)
    if len(idx) == 0:
        return {"n": 0}
    uniq = idx.unique().sort_values()
    expected = hourly_index(uniq.min(), uniq.max())
    steps = pd.Series(uniq).diff().dropna()
    return {
        "n": len(idx),
        "start": uniq.min(),
        "end": uniq.max(),
        "expected_hours": len(expected),
        "duplicates": int(idx.duplicated().sum()),
        "missing_hours": int(len(expected.difference(uniq))),
        "non_hourly_steps": int((steps % pd.Timedelta(hours=1) != pd.Timedelta(0)).sum()),
        "tz_aware": idx.tz is not None,
    }


def max_gap_length(s: pd.Series) -> int:
    """Longest run of consecutive NaN values."""
    isna = s.isna().to_numpy()
    if not isna.any():
        return 0
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], isna.astype(int), [0]]))))[::2]
    return int(runs.max()) if len(runs) else 0


def interpolate_limited(s: pd.Series, max_gap: int) -> tuple[pd.Series, int]:
    """Time-interpolate interior NaN runs of length ``<= max_gap``; return (series, n_filled)."""
    if max_gap <= 0 or not s.isna().any():
        return s, 0
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    interp = s.interpolate(method="time", limit_area="inside")
    fill = isna & (run_len <= max_gap) & interp.notna()
    out = s.copy()
    out[fill] = interp[fill]
    return out, int(fill.sum())


def mad_outliers(s: pd.Series, window: int, threshold: float, season: int = 24, n_seasons: int = 7) -> pd.Series:
    """Flag points far from a trailing seasonal reference (robust z-score via MAD).

    Reference = median of the same hour over the previous ``n_seasons`` periods,
    so the daily cycle does not inflate the dispersion. Only past values are used.
    """
    ref = pd.concat([s.shift(season * k) for k in range(1, n_seasons + 1)], axis=1).median(axis=1)
    resid = s - ref
    past = resid.shift(1)
    med = past.rolling(window, min_periods=season).median()
    mad = (past - med).abs().rolling(window, min_periods=season).median()
    robust_z = (resid - med).abs() / (1.4826 * mad.replace(0, np.nan))
    # Spike test: the point departs from BOTH neighbours in the same direction.
    # A level shift (holiday, heat wave, step at midnight) departs from only one
    # neighbour and is kept; recording errors are isolated spikes. Uses t+1,
    # which is acceptable for historical QA (documented in the leakage audit).
    d_prev, d_next = s - s.shift(1), s - s.shift(-1)
    same_dir = np.sign(d_prev) == np.sign(d_next)
    spike_mag = np.minimum(d_prev.abs(), d_next.abs()).where(same_dir, 0.0)
    scale = 1.4826 * s.diff().abs().shift(1).rolling(window, min_periods=season).median()
    spike = spike_mag / scale.replace(0, np.nan) > threshold
    return (robust_z > threshold) & spike


def clean_load(ons_long: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean ONS long data into a wide hourly frame (timestamp x subsystem id)."""
    pcfg = cfg["preprocessing"]["load"]
    series, report = {}, []
    for sub, g in ons_long.groupby("subsystem"):
        info = validate_hourly_index(g["timestamp"])
        g = g.groupby("timestamp", as_index=True)["load_mw"].mean()  # duplicates -> mean
        invalid = g < pcfg["min_valid_mw"]
        g = g.mask(invalid)
        s = g.reindex(hourly_index(g.index.min(), g.index.max()))
        missing_after_reindex = int(s.isna().sum())
        outliers = mad_outliers(s, pcfg["outlier_window_hours"], pcfg["outlier_mad_threshold"])
        s = s.mask(outliers)
        s, n_filled = interpolate_limited(s, pcfg["max_interp_gap_hours"])
        series[sub] = s
        report.append(
            {
                "subsystem": sub,
                "start": info["start"],
                "end": info["end"],
                "raw_rows": info["n"],
                "expected_hours": info["expected_hours"],
                "duplicate_timestamps": info["duplicates"],
                "missing_hours": info["missing_hours"],
                "invalid_values": int(invalid.sum()),
                "nan_after_reindex": missing_after_reindex,
                "outliers_removed": int(outliers.sum()),
                "interpolated": n_filled,
                "remaining_nan": int(s.isna().sum()),
                "max_remaining_gap_h": max_gap_length(s),
            }
        )
    wide = pd.DataFrame(series)
    wide.index.name = "timestamp"
    return wide, pd.DataFrame(report)


def clean_weather(weather_long: pd.DataFrame, cfg: dict[str, Any], variables: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean station data. Returns (clean long frame, quality report per station-year).

    Data are restricted to the configured years in local time (the UTC->local
    shift moves the first 3 hours of each yearly file into the previous year).
    """
    wcfg = cfg["preprocessing"]["weather"]
    years = cfg["data"]["years"]
    weather_long = weather_long[weather_long["timestamp"].dt.year.isin(years)]
    ranges = wcfg["valid_ranges"]
    out_frames, report = [], []
    for sid, g in weather_long.groupby("station_id"):
        n_raw = len(g)
        dups = int(g["timestamp"].duplicated().sum())
        g = g.groupby("timestamp")[variables].mean()
        full = g.reindex(hourly_index(g.index.min(), g.index.max()))
        stats: dict[str, Any] = {"station_id": sid}
        invalid_total = 0
        for var in variables:
            lo, hi = ranges.get(var, (-np.inf, np.inf))
            bad = (full[var] < lo) | (full[var] > hi)
            invalid_total += int(bad.sum())
            full[var] = full[var].mask(bad)
        out_t = mad_outliers(full["temp"], 168, wcfg["outlier_mad_threshold"])
        full["temp"] = full["temp"].mask(out_t)
        interp_counts = {}
        for var in variables:
            full[var], interp_counts[var] = interpolate_limited(full[var], wcfg["max_interp_gap_hours"])
        for year, gy in full.groupby(full.index.year):
            expected = len(hourly_index(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31 23:00")))
            coverage = float(gy["temp"].notna().sum() / expected)
            included = coverage >= wcfg["min_station_coverage"]
            row = {
                **stats,
                "year": int(year),
                "raw_rows": int(n_raw),
                "duplicate_timestamps": dups,
                "invalid_values_all_vars": invalid_total,
                "temp_outliers_removed": int(out_t[gy.index].sum()),
                "temp_interpolated": interp_counts["temp"],
                "expected_hours": expected,
                "temp_coverage": round(coverage, 4),
                "max_temp_gap_h": max_gap_length(gy["temp"]),
                **{f"{v}_missing_pct": round(100 * float(gy[v].isna().mean()), 2) for v in variables},
                "reliability_score": round(coverage * (1 - min(1.0, out_t[gy.index].mean() * 10)), 4),
                "included": bool(included),
            }
            report.append(row)
            if not included:
                full.loc[gy.index, variables] = np.nan
        full["station_id"] = sid
        out_frames.append(full.rename_axis("timestamp").reset_index())
    clean = pd.concat(out_frames, ignore_index=True)
    rep = pd.DataFrame(report).sort_values(["station_id", "year"]).reset_index(drop=True)
    n_ex = int((~rep["included"]).sum())
    if n_ex:
        log.warning("%d station-years excluded for coverage below %.0f%%", n_ex, 100 * wcfg["min_station_coverage"])
    return clean, rep
