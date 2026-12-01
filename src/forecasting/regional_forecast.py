"""Operational forecasts per series from the end of the available data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Settings
from src.features.engineering import SeriesData
from src.features.weather import weather_scenario
from src.models import make_model
from src.models.model_selection import load_persisted
from src.utils.date_utils import future_index
from src.utils.file_utils import read_json
from src.utils.logging_utils import get_logger

log = get_logger("forecasting.regional")


def resolve_model(s: Settings, series_id: str, model: str) -> str:
    """Map ``champion`` to the selected model of the series."""
    if model != "champion":
        return model
    path = s.reports_dir / "metrics" / "champions.json"
    if not path.exists():
        raise FileNotFoundError("champions.json not found: run `--task backtesting` before forecasting with --model champion")
    champs = read_json(path)
    if series_id not in champs:
        raise KeyError(f"no champion recorded for {series_id}")
    return champs[series_id]["model"]


def forecast_series(
    s: Settings,
    data: SeriesData,
    model_name: str,
    horizon: int,
    weather_mode: str | None = None,
    origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Forecast ``horizon`` hours of one series with one model."""
    fcfg = s["forecast"]
    weather_mode = weather_mode or fcfg["weather_mode"]
    origin = pd.Timestamp(origin) if origin is not None else data.end + pd.Timedelta(hours=1)
    resolved = resolve_model(s, data.series_id, model_name)
    model = load_persisted(s, data.series_id, resolved)
    if model is None or model.history_end != origin - pd.Timedelta(hours=1):
        horizons = sorted({int(h) for h in s["backtesting"]["horizons_hours"]} | {int(horizon)})
        model = make_model(resolved, s.raw, data.series_id).fit(data.history(origin), horizons)
    elif resolved == "gbm" and horizon > max(model._buckets):
        model = make_model(resolved, s.raw, data.series_id).fit(data.history(origin), sorted(set(model._buckets) | {int(horizon)}))
    if model.max_horizon and horizon > model.max_horizon:
        log.warning("%s limited to %d h; %s forecast truncated", resolved, model.max_horizon, data.series_id)
        horizon = model.max_horizon
    fidx = future_index(origin, horizon)
    ff = fcfg.get("weather_forecast_file")
    weather = weather_scenario(data.weather, origin, fidx, weather_mode, forecast_file=Path(ff) if ff else None, zone=data.series_id)
    p = model.predict(fidx, weather)
    return pd.DataFrame(
        {
            "series": data.series_id,
            "model": resolved,
            "requested_model": model_name,
            "weather_mode": "scenario_climatology" if weather_mode == "climatology" else weather_mode,
            "origin": origin,
            "timestamp": fidx,
            "horizon_h": np.arange(1, len(fidx) + 1),
            "yhat": p["yhat"].to_numpy(),
            "yhat_lower": p["yhat_lower"].to_numpy(),
            "yhat_upper": p["yhat_upper"].to_numpy(),
            "temp_scenario": weather["temp"].to_numpy(),
        }
    )


def run_regional_forecasts(
    s: Settings, data: dict[str, SeriesData], series: list[str], models: list[str], horizon: int, weather_mode: str | None = None
) -> pd.DataFrame:
    frames = []
    for sid in series:
        for m in models:
            try:
                frames.append(forecast_series(s, data[sid], m, horizon, weather_mode))
                log.info("forecast %s %s %dh done", sid, m, horizon)
            except Exception as err:  # noqa: BLE001 - report and continue with other series/models
                log.error("forecast failed for %s/%s: %s", sid, m, err)
    if not frames:
        raise RuntimeError("no forecast could be produced")
    return pd.concat(frames, ignore_index=True)


def forecast_summary(fc: pd.DataFrame) -> dict[str, Any]:
    return {
        "series": sorted(fc["series"].unique()),
        "models": sorted(fc["model"].unique()),
        "origin": str(fc["origin"].min()),
        "horizon_h": int(fc["horizon_h"].max()),
        "rows": len(fc),
    }
