"""Champion selection per series, and persistence of trained models.

Score (lower is better), computed on the configured backtest period and
weather mode (default: validation period, climatology weather, i.e. only
information available at the origin):

    score = sum_k w_k * metric_k / min_over_models(metric_k)

over WAPE, RMSE, |Bias%|, stability (std of WAPE across origins) and daily
peak error, each averaged across horizons with ``horizon_weights``. Ratios to
the best model make metrics with different units comparable. Ties are broken
by fit time (computational cost).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Settings
from src.models.base import Forecaster
from src.utils.file_utils import write_json

VERSION = "1.0.0"


def _folder(model_name: str) -> str:
    return "baseline" if model_name.startswith("persistence") else model_name


def selection_table(hmetrics: pd.DataFrame, by_origin: pd.DataFrame, bt: pd.DataFrame, s: Settings) -> pd.DataFrame:
    msel = s["model_selection"]
    period = msel["period"] if msel["period"] in hmetrics["period"].unique() else hmetrics["period"].unique()[0]
    mode = msel["weather_mode"]
    hw = {int(k): float(v) for k, v in msel["horizon_weights"].items()}
    m = hmetrics[(hmetrics["period"] == period) & (hmetrics["weather_mode"] == mode) & (hmetrics["horizon_h"].isin(hw))].copy()
    m["w"] = m["horizon_h"].map(hw)
    m["abs_bias_pct"] = m["Bias_pct"].abs()
    agg = m.groupby(["series", "model"]).apply(
        lambda g: pd.Series(
            {
                "wape": np.average(g["WAPE"], weights=g["w"]),
                "rmse": np.average(g["RMSE"], weights=g["w"]),
                "abs_bias_pct": np.average(g["abs_bias_pct"], weights=g["w"]),
                "peak_error": np.average(g["Peak_error_pct"].fillna(g["Peak_error_pct"].mean()), weights=g["w"]),
            }
        ),
        include_groups=False,
    )
    bo = by_origin[(by_origin["period"] == period) & (by_origin["weather_mode"] == mode)]
    agg["stability"] = bo.groupby(["series", "model"])["WAPE"].std().reindex(agg.index).fillna(0.0)
    sub = bt[(bt["period"] == period) & (bt["weather_mode"] == mode)]
    agg["mean_fit_seconds"] = (
        sub.groupby(["series", "model", "origin"])["fit_seconds"].first().groupby(["series", "model"]).mean().reindex(agg.index)
    )
    agg = agg.reset_index()
    weights = msel["score_weights"]
    agg["score"] = 0.0
    for metric, w in weights.items():
        best = agg.groupby("series")[metric].transform("min").replace(0, np.nan)
        ratio = (agg[metric] / best).fillna(1.0)
        agg["score"] += float(w) * ratio
    agg = agg.sort_values(["series", "score", "mean_fit_seconds"]).reset_index(drop=True)
    agg["rank"] = agg.groupby("series").cumcount() + 1
    agg.insert(0, "selection_period", period)
    agg.insert(1, "selection_weather_mode", mode)
    return agg


def select_champions(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
    champs = {}
    for sid, g in table.groupby("series"):
        top = g.sort_values("rank").iloc[0]
        champs[sid] = {
            "model": top["model"],
            "score": float(top["score"]),
            "wape": float(top["wape"]),
            "runner_up": g.sort_values("rank").iloc[1]["model"] if len(g) > 1 else None,
            "selection_period": top["selection_period"],
            "selection_weather_mode": top["selection_weather_mode"],
        }
    return champs


def ranking_by_horizon(hmetrics: pd.DataFrame) -> pd.DataFrame:
    """Rank models by WAPE within each period/series/weather mode/horizon."""
    r = hmetrics.copy()
    r["rank_wape"] = r.groupby(["period", "series", "weather_mode", "horizon_h"])["WAPE"].rank(method="min")
    return r.sort_values(["period", "series", "weather_mode", "horizon_h", "rank_wape"])


def persist_model(model: Forecaster, s: Settings, data_label: str) -> dict[str, Any]:
    """Save a fitted model with metadata; returns the metadata record."""
    folder = s.models_dir / _folder(model.name)
    path = folder / f"{model.series_id}_{model.name}.pkl"
    model.save(path)
    meta = {
        "series": model.series_id,
        "model_type": model.name,
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_label": data_label,
        "training_start": model.train_start,
        "training_end": model.history_end,
        "parameters": model.params(),
        "artifact": str(path.relative_to(s.root)) if path.is_relative_to(s.root) else str(path),
    }
    write_json(meta, path.with_suffix(".json"))
    return meta


def load_persisted(s: Settings, series_id: str, model_name: str) -> Forecaster | None:
    path = s.models_dir / _folder(model_name) / f"{series_id}_{model_name}.pkl"
    return Forecaster.load(path) if Path(path).exists() else None
