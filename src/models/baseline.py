"""Seasonal-naive persistence baselines (24 h and 168 h)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.engineering import SeriesData
from src.models.base import Forecaster, check_history


class SeasonalNaive(Forecaster):
    """``yhat(t) = y(t - k*season)`` with ``k = ceil(lead/season)`` (last observed season repeated).

    Prediction intervals: empirical quantiles of in-sample seasonal-naive
    errors over the last 8 weeks, widened by ``sqrt(k)``.
    """

    uses_weather = False

    def __init__(self, cfg: dict[str, Any], series_id: str, season: int) -> None:
        super().__init__(cfg, series_id)
        self.season = season
        self.name = f"persistence_{season}"
        self.alpha = 1 - cfg["forecast"]["interval_level"]

    def fit(self, history: SeriesData, horizons: list[int]) -> SeasonalNaive:
        check_history(history, self.name)
        y = history.load.asfreq("h")
        self._y = y.ffill()  # fallback for isolated gaps when repeating the last season
        err = (y - y.shift(self.season)).dropna().iloc[-24 * 56 :]
        self._q_lo, self._q_hi = np.quantile(err, [self.alpha / 2, 1 - self.alpha / 2]) if len(err) else (0.0, 0.0)
        self.history_end = y.index.max()
        self.train_start = y.index.min()
        self.fit_info = {"season": self.season, "residual_q_lo": float(self._q_lo), "residual_q_hi": float(self._q_hi)}
        return self

    def _predict(self, future_idx: pd.DatetimeIndex, future_weather: pd.DataFrame) -> pd.DataFrame:
        lead = ((future_idx - self.history_end) / pd.Timedelta(hours=1)).astype(int)
        k = np.ceil(lead / self.season).astype(int)
        src = future_idx - pd.to_timedelta(k * self.season, unit="h")
        yhat = self._y.reindex(src).to_numpy()
        widen = np.sqrt(k)
        return pd.DataFrame(
            {"yhat": yhat, "yhat_lower": yhat + self._q_lo * widen, "yhat_upper": yhat + self._q_hi * widen},
            index=future_idx,
        )
