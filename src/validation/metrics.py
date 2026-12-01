"""Forecast error metrics.

Definitions (``e = yhat - y``):

- MAE = mean|e|; RMSE = sqrt(mean e^2)
- WAPE = sum|e| / sum|y| (robust to small loads; primary metric)
- MAPE = mean(|e|/|y|) over |y| > eps (reported, not used alone)
- Bias = mean(e) (MW; positive = over-forecast); Bias% = sum(e)/sum(y)
- NRMSE = RMSE / mean(y)
- Coverage = share of y inside [lower, upper]
- Peak error = mean |daily max yhat - daily max y| / daily max y
- Peak timing = mean |argmax hour yhat - argmax hour y| (hours, per day)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(yhat - y)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yhat - y) ** 2)))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    den = np.sum(np.abs(y))
    return float(100 * np.sum(np.abs(yhat - y)) / den) if den > EPS else np.nan


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.abs(y) > EPS
    return float(100 * np.mean(np.abs(yhat[m] - y[m]) / np.abs(y[m]))) if m.any() else np.nan


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(yhat - y))


def bias_pct(y: np.ndarray, yhat: np.ndarray) -> float:
    den = np.sum(y)
    return float(100 * np.sum(yhat - y) / den) if abs(den) > EPS else np.nan


def nrmse(y: np.ndarray, yhat: np.ndarray) -> float:
    mu = np.mean(y)
    return float(100 * rmse(y, yhat) / mu) if abs(mu) > EPS else np.nan


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    ok = ~np.isnan(lo) & ~np.isnan(hi)
    return float(100 * np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else np.nan


def peak_errors(df: pd.DataFrame) -> tuple[float, float]:
    """(mean abs % error of daily peak, mean abs peak-hour error) for a frame with timestamp, y_true, yhat."""
    d = df.assign(date=df["timestamp"].dt.normalize())
    g = d.groupby("date")
    counts = g["y_true"].transform("size")
    d = d[counts >= 20]  # full-ish days only
    if d.empty:
        return np.nan, np.nan
    g = d.groupby("date")
    ymax, pmax = g["y_true"].max(), g["yhat"].max()
    hy = d.loc[g["y_true"].idxmax(), ["date", "timestamp"]].set_index("date")["timestamp"].dt.hour
    hp = d.loc[g["yhat"].idxmax(), ["date", "timestamp"]].set_index("date")["timestamp"].dt.hour
    return float(100 * np.mean(np.abs(pmax - ymax) / ymax)), float(np.mean(np.abs(hp - hy)))


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """All metrics for a frame with ``y_true, yhat`` (+ optional ``yhat_lower, yhat_upper, timestamp``)."""
    d = df.dropna(subset=["y_true", "yhat"])
    if d.empty:
        return {"n": 0}
    y, p = d["y_true"].to_numpy(float), d["yhat"].to_numpy(float)
    out = {
        "n": len(d),
        "MAE": mae(y, p),
        "RMSE": rmse(y, p),
        "WAPE": wape(y, p),
        "MAPE": mape(y, p),
        "Bias": bias(y, p),
        "Bias_pct": bias_pct(y, p),
        "NRMSE": nrmse(y, p),
    }
    if {"yhat_lower", "yhat_upper"} <= set(d.columns):
        out["Coverage"] = coverage(y, d["yhat_lower"].to_numpy(float), d["yhat_upper"].to_numpy(float))
    if "timestamp" in d:
        out["Peak_error_pct"], out["Peak_timing_h"] = peak_errors(d)
    return out


def grouped_metrics(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key, strict=True)), **compute_metrics(g)})
    return pd.DataFrame(rows)
