"""Common forecaster interface.

Contract (enforced by the backtester and tests):

- ``fit(history, horizons)`` receives only information available before the
  forecast origin (:meth:`SeriesData.history`).
- ``predict(future_idx, future_weather)`` receives the forecast timestamps
  (starting at the origin) and the weather assumed for them; it returns a
  DataFrame indexed by ``future_idx`` with ``yhat, yhat_lower, yhat_upper``.
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from src.features.engineering import SeriesData


class LeakageError(RuntimeError):
    """Raised when a model would use information from on or after the forecast origin."""


class Forecaster(ABC):
    name: str = "base"
    uses_weather: bool = True
    max_horizon: int | None = None

    def __init__(self, cfg: dict[str, Any], series_id: str) -> None:
        self.cfg = cfg
        self.series_id = series_id
        self.history_end: pd.Timestamp | None = None
        self.train_start: pd.Timestamp | None = None
        self.fit_info: dict[str, Any] = {}

    @abstractmethod
    def fit(self, history: SeriesData, horizons: list[int]) -> Forecaster: ...

    @abstractmethod
    def _predict(self, future_idx: pd.DatetimeIndex, future_weather: pd.DataFrame) -> pd.DataFrame: ...

    def predict(self, future_idx: pd.DatetimeIndex, future_weather: pd.DataFrame | None = None) -> pd.DataFrame:
        if self.history_end is None:
            raise RuntimeError(f"{self.name} must be fitted before predict()")
        if future_idx.min() <= self.history_end:
            raise LeakageError(f"{self.name}: forecast starts at {future_idx.min()} but history ends at {self.history_end}")
        out = self._predict(future_idx, future_weather if future_weather is not None else pd.DataFrame(index=future_idx))
        out = out.reindex(future_idx)[["yhat", "yhat_lower", "yhat_upper"]]
        return out.clip(lower=0.0)  # load cannot be negative

    def params(self) -> dict[str, Any]:
        return {"model": self.name, **self.fit_info}

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path: Path) -> Forecaster:
        with open(path, "rb") as fh:
            return pickle.load(fh)


def check_history(history: SeriesData, name: str) -> pd.Series:
    y = history.load.dropna()
    if len(y) < 24 * 14:
        raise ValueError(f"{name}: not enough history ({len(y)} h) for series {history.series_id}")
    return y
