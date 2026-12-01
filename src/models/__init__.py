"""Model registry and factory."""

from __future__ import annotations

from typing import Any

from src.models.base import Forecaster

MODEL_NAMES = ["persistence_24", "persistence_168", "gbm", "prophet", "sarimax"]


def make_model(name: str, cfg: dict[str, Any], series_id: str, cache: dict[str, Any] | None = None) -> Forecaster:
    """Instantiate a forecaster by name. ``cache`` carries SARIMAX order selections across fits."""
    if name.startswith("persistence_"):
        from src.models.baseline import SeasonalNaive

        return SeasonalNaive(cfg, series_id, season=int(cfg["models"][name]["season"]))
    if name == "gbm":
        from src.models.gbm_model import GBMForecaster

        return GBMForecaster(cfg, series_id)
    if name == "prophet":
        from src.models.prophet_model import ProphetForecaster

        return ProphetForecaster(cfg, series_id)
    if name == "sarimax":
        from src.models.sarimax_model import SarimaxForecaster

        return SarimaxForecaster(cfg, series_id, order_cache=(cache if cache is not None else {}).setdefault("sarimax_orders", {}))
    raise ValueError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")
