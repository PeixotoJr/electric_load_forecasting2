"""Shared fixtures: small, deterministic synthetic data (no network)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.features.engineering import SeriesData  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    """Real config with all output paths redirected to a temporary directory."""
    s = load_settings(ROOT / "config" / "config.yaml")
    s.raw = copy.deepcopy(s.raw)
    for key in ("data_dir", "reports_dir", "models_dir", "logs_dir"):
        s.raw["paths"][key] = str(tmp_path / key)
        (tmp_path / key).mkdir(parents=True, exist_ok=True)
    return s


def make_toy_series(weeks: int = 8, start: str = "2024-01-01", seed: int = 0, series_id: str = "SECO") -> SeriesData:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=24 * 7 * weeks, freq="h", name="timestamp")
    hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    temp = 22 + 5 * np.cos(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 0.5, len(idx))
    load = 40000 * (1 + 0.1 * np.cos(2 * np.pi * (hour - 15) / 24)) * np.where(dow >= 5, 0.9, 1.0) + 600 * np.clip(temp - 24, 0, None)
    load = load * (1 + rng.normal(0, 0.003, len(idx)))
    weather = pd.DataFrame(
        {
            "temp": temp,
            "temp_max": temp + 0.4,
            "temp_min": temp - 0.4,
            "rh": 70 - (temp - 22),
            "wind": 2.0 + rng.random(len(idx)),
            "precip": 0.0,
            "pressure": 925.0,
            "temp_std": 1.0,
            "temp_station_max": temp + 2,
            "temp_station_min": temp - 2,
            "n_stations": 5,
            "weather_imputed": 0,
        },
        index=idx,
    )
    months = pd.date_range(pd.Timestamp(start) - pd.DateOffset(months=14), periods=30, freq="MS")
    ibc = pd.Series(140 + np.arange(len(months)) * 0.2, index=months)
    return SeriesData(series_id, pd.Series(load, index=idx, name=series_id), weather, ["SP"], ibc, 2)


@pytest.fixture
def toy_series() -> SeriesData:
    return make_toy_series()
