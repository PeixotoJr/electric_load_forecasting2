"""SARIMAX (statsmodels) with daily seasonal period and exogenous regressors.

- Seasonal period 24 h; the weekly pattern enters through calendar dummies
  and weekly Fourier terms (a 168-h seasonal ARIMA is computationally
  impractical on hourly data).
- Trained on a trailing window (``train_window_hours``) for tractability.
- Order chosen by AIC/BIC among configured candidates; optionally cached per
  series so that backtests re-select only at the first origin (documented).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.features.engineering import SeriesData, build_design
from src.models.base import Forecaster, check_history


class SarimaxForecaster(Forecaster):
    name = "sarimax"

    def __init__(self, cfg: dict[str, Any], series_id: str, order_cache: dict[str, Any] | None = None) -> None:
        super().__init__(cfg, series_id)
        self.order_cache = order_cache
        self.max_horizon = cfg["forecast"].get("max_horizon_by_model", {}).get("sarimax")

    def _exog_cols(self, X: pd.DataFrame) -> list[str]:
        cols: list[str] = []
        for c in self.cfg["models"]["sarimax"]["exog"]:
            if c == "fourier_week":
                cols += [k for k in X.columns if k.startswith("fw_")]
            elif c in X.columns:
                cols.append(c)
        return cols

    def _build(self, y: pd.Series, exog: np.ndarray, order: tuple, sorder: tuple) -> SARIMAX:
        # trend="c": with d=0 and standardized (zero-mean) exogenous variables the
        # level must come from a constant, otherwise long-horizon forecasts decay
        # towards zero. Stationarity/invertibility constraints prevent explosive
        # AR roots that made multi-week forecasts diverge.
        return SARIMAX(
            y,
            exog=exog,
            order=order,
            seasonal_order=sorder,
            trend=self.cfg["models"]["sarimax"].get("trend", "c"),
            enforce_stationarity=True,
            enforce_invertibility=True,
        )

    def _fit_one(self, y: pd.Series, exog: np.ndarray, order: tuple, sorder: tuple) -> Any:
        mod = self._build(y, exog, order, sorder)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            return mod.fit(disp=False, maxiter=self.cfg["models"]["sarimax"]["maxiter"], method="lbfgs")

    def fit(self, history: SeriesData, horizons: list[int]) -> SarimaxForecaster:
        check_history(history, self.name)
        scfg = self.cfg["models"]["sarimax"]
        y = history.load.asfreq("h")
        y = y.iloc[-int(scfg["train_window_hours"]) :]
        self._data = history
        X = build_design(history, y.index, history.weather, self.cfg, min_lag=None)
        cols = self._exog_cols(X)
        ex = X[cols].ffill().bfill()
        # drop regressors that are constant in the window (e.g. no holiday) -> singular design
        self._cols = [c for c in cols if ex[c].std() > 1e-9]
        self._dropped_exog = sorted(set(cols) - set(self._cols))
        ex = ex[self._cols]
        self._mu, self._sd = ex.mean(), ex.std()
        exog = ((ex - self._mu) / self._sd).to_numpy()
        # standardize the target as well (MW-scale values hamper the optimizer)
        self._ym, self._ys = float(y.mean()), float(y.std())
        y_model = (y - self._ym) / self._ys
        y_model.index.freq = "h"

        cached = self.order_cache.get(self.series_id) if self.order_cache is not None else None
        candidates = [cached] if cached else [(tuple(c["order"]), tuple(c["seasonal_order"])) for c in scfg["candidates"]]
        crit = scfg.get("selection_criterion", "aic")
        best, best_val, tried = None, np.inf, []
        for order, sorder in candidates:
            try:
                res = self._fit_one(y_model, exog, order, sorder)
                val = getattr(res, crit)
                tried.append({"order": order, "seasonal_order": sorder, "aic": float(res.aic), "bic": float(res.bic)})
                if np.isfinite(val) and val < best_val:
                    best, best_val = (res, order, sorder), val
            except (np.linalg.LinAlgError, ValueError) as err:
                tried.append({"order": order, "seasonal_order": sorder, "error": str(err)})
        if best is None:
            raise RuntimeError(f"SARIMAX: no candidate converged for {self.series_id}: {tried}")
        self._res, order, sorder = best
        self._spec = {"y": y_model, "exog": exog, "order": order, "seasonal_order": sorder}
        if self.order_cache is not None and not cached:
            self.order_cache[self.series_id] = (order, sorder)
        resid = pd.Series(self._res.resid).iloc[48:].dropna()
        lb = acorr_ljungbox(resid, lags=[24], return_df=True)["lb_pvalue"].iloc[0] if len(resid) > 60 else np.nan
        self.history_end = history.load.index.max()
        self.train_start = y.index.min()
        self.fit_info = {
            "order": list(order),
            "seasonal_order": list(sorder),
            "criterion": crit,
            "aic": float(self._res.aic),
            "bic": float(self._res.bic),
            "ljung_box_p_lag24": float(lb),
            "train_hours": len(y),
            "exog": self._cols,
            "exog_dropped_constant": self._dropped_exog,
            "candidates_tried": tried,
            "order_from_cache": bool(cached),
        }
        return self

    def _predict(self, future_idx: pd.DatetimeIndex, future_weather: pd.DataFrame) -> pd.DataFrame:
        if self.max_horizon and len(future_idx) > self.max_horizon:
            raise ValueError(f"SARIMAX horizon limited to {self.max_horizon} h (requested {len(future_idx)})")
        weather = pd.concat([self._data.weather, future_weather[~future_weather.index.isin(self._data.weather.index)]]).sort_index()
        X = build_design(self._data, future_idx, weather, self.cfg, min_lag=None)
        exog = ((X[self._cols].ffill().bfill() - self._mu) / self._sd).to_numpy()
        fc = self._res.get_forecast(steps=len(future_idx), exog=exog)
        ci = np.asarray(fc.conf_int(alpha=self.cfg["models"]["sarimax"]["alpha"]))
        mean = np.asarray(fc.predicted_mean)
        return pd.DataFrame(
            {
                "yhat": mean * self._ys + self._ym,
                "yhat_lower": ci[:, 0] * self._ys + self._ym,
                "yhat_upper": ci[:, 1] * self._ys + self._ym,
            },
            index=future_idx,
        )

    # Persist parameters + training window only; the full results object keeps
    # per-step state covariances (~100 MB). The filter is rebuilt on load with
    # the same parameters (no re-estimation), giving identical forecasts.
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if "_res" in state:
            state["_params"] = np.asarray(state.pop("_res").params)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if "_params" in state and "_spec" in state:
            sp = self._spec
            mod = self._build(sp["y"], sp["exog"], sp["order"], sp["seasonal_order"])
            self._res = mod.filter(self._params)
