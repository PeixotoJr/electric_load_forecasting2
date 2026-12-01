"""HistGradientBoosting (champion of the original notebook), made horizon-safe.

Intervals: split-conformal. For each horizon bucket a model is first fitted
without the last ``calibration_hours`` of history; empirical quantiles of its
errors on that held-out block (a genuine out-of-sample, H-step-ahead error
sample) give the interval offsets. The final model is then refitted on all
history. (In-sample quantile-loss models under-covered: ~55-80% for a 90%
nominal level in the first backtest.)

The original model used ``load_lag_24`` for every hour of 2025, i.e. it was a
24-hour-ahead model. Here a separate model is trained per horizon bucket
``H`` using only load lags ``>= H`` (direct multi-horizon strategy), so each
step of the forecast uses load known at the origin.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features.engineering import SeriesData, build_design
from src.models.base import Forecaster, check_history
from src.utils.date_utils import hourly_index

EXCLUDE = {"year", "day", "doy"}


class GBMForecaster(Forecaster):
    name = "gbm"

    def fit(self, history: SeriesData, horizons: list[int]) -> GBMForecaster:
        y = check_history(history, self.name)
        mcfg = self.cfg["models"]["gbm"]
        win = mcfg.get("train_window_hours")
        idx = hourly_index(y.index.min(), y.index.max())
        if win:
            idx = idx[-int(win) :]
        self._data = history
        self._buckets = sorted(set(int(h) for h in horizons))
        self._models: dict[int, dict[str, HistGradientBoostingRegressor]] = {}
        self._cols: dict[int, list[str]] = {}
        q_lo, q_hi = mcfg.get("interval_quantiles", [0.05, 0.95])
        calib = int(mcfg.get("calibration_hours", 672))
        seed = self.cfg["project"]["random_seed"]
        common = dict(
            max_iter=mcfg["max_iter"], learning_rate=mcfg["learning_rate"], max_leaf_nodes=mcfg["max_leaf_nodes"], random_state=seed
        )
        self._offsets: dict[int, tuple[float, float]] = {}
        target = history.load.reindex(idx)
        ok = target.notna()
        for H in self._buckets:
            X = build_design(history, idx, history.weather, self.cfg, min_lag=H)
            cols = [c for c in X.columns if c not in EXCLUDE]
            Xf, yf = X.loc[ok, cols], target[ok]
            n_cal = min(calib, len(Xf) // 4)  # short histories: calibrate on the last quarter
            cal = Xf.index >= Xf.index.max() - pd.Timedelta(hours=n_cal - 1)
            if cal.sum() >= 48 and (~cal).sum() >= 24 * 14:
                m_cal = HistGradientBoostingRegressor(**common).fit(Xf[~cal], yf[~cal])
                resid = yf[cal].to_numpy() - m_cal.predict(Xf[cal])
                self._offsets[H] = (float(np.quantile(resid, q_lo)), float(np.quantile(resid, q_hi)))
            else:
                self._offsets[H] = (np.nan, np.nan)
            self._models[H] = {"mean": HistGradientBoostingRegressor(**common).fit(Xf, yf)}
            self._cols[H] = cols
        self.history_end = history.load.index.max()
        self.train_start = idx.min()
        self.fit_info = {
            "horizon_buckets": self._buckets,
            "n_features": {int(k): len(v) for k, v in self._cols.items()},
            "train_hours": len(idx),
            "interval_method": "split_conformal",
            "conformal_offsets": {int(k): [round(v[0], 1), round(v[1], 1)] for k, v in self._offsets.items()},
            **{k: mcfg[k] for k in ("max_iter", "learning_rate", "max_leaf_nodes")},
        }
        return self

    def _predict(self, future_idx: pd.DatetimeIndex, future_weather: pd.DataFrame) -> pd.DataFrame:
        weather = pd.concat([self._data.weather, future_weather[~future_weather.index.isin(self._data.weather.index)]]).sort_index()
        lead = ((future_idx - self.history_end) / pd.Timedelta(hours=1)).astype(int).to_numpy()
        out = pd.DataFrame(index=future_idx, columns=["yhat", "yhat_lower", "yhat_upper"], dtype=float)
        remaining = np.ones(len(future_idx), dtype=bool)
        for H in self._buckets:
            sel = remaining & (lead <= H)
            if H == self._buckets[-1]:
                sel = remaining  # steps beyond the largest bucket use it (lags become missing -> handled natively)
            if not sel.any():
                continue
            idx = future_idx[sel]
            X = build_design(self._data, idx, weather, self.cfg, min_lag=H)[self._cols[H]]
            mean = self._models[H]["mean"].predict(X)
            lo_off, hi_off = self._offsets[H]
            out.loc[idx, "yhat"] = mean
            out.loc[idx, "yhat_lower"] = mean + min(lo_off, 0.0)
            out.loc[idx, "yhat_upper"] = mean + max(hi_off, 0.0)
            remaining &= ~sel
        return out

    def feature_importance_proxy(self) -> dict[str, Any]:
        return {"buckets": self._buckets, "columns": self._cols}


def make_gbm(cfg: dict[str, Any], series_id: str) -> GBMForecaster:
    return GBMForecaster(cfg, series_id)
