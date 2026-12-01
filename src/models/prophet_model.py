"""Prophet with holidays, conditional daily seasonality and weather regressors.

Hourly load has a different daily shape on working and non-working days, so
by default the plain daily seasonality is replaced by two conditional daily
seasonalities (``working_day`` / ``non_working_day``). This is configurable
and evaluated by the backtest rather than assumed.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.features.engineering import SeriesData, build_design
from src.models.base import Forecaster, check_history
from src.preprocessing.time_features import holiday_table


def _silence() -> None:
    for name in ("cmdstanpy", "prophet", "prophet.plot"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.CRITICAL)
        lg.propagate = False
        lg.disabled = True  # cmdstanpy resets its level on first use; `disabled` survives that


_silence()


class ProphetForecaster(Forecaster):
    name = "prophet"

    def fit(self, history: SeriesData, horizons: list[int]) -> ProphetForecaster:
        from prophet import Prophet

        _silence()
        y = check_history(history, self.name)
        pcfg = self.cfg["models"]["prophet"]
        win = pcfg.get("train_window_hours")
        if win:
            y = y.loc[y.index.max() - pd.Timedelta(hours=int(win) - 1) :]
        self._data = history
        self._regs = list(pcfg.get("regressors", []))
        X = build_design(history, y.index, history.weather, self.cfg, min_lag=None)
        df = pd.DataFrame({"ds": y.index, "y": y.to_numpy()})
        for r in self._regs:
            df[r] = X[r].to_numpy()
        df["working_day"] = X["is_working_day"].to_numpy().astype(bool)
        df["non_working_day"] = ~df["working_day"]
        df = df.dropna()
        years = list(range(y.index.min().year, y.index.max().year + 3))
        conditional = pcfg.get("conditional_daily", True)
        daily = pcfg.get("daily_seasonality", 6)
        m = Prophet(
            growth="linear",
            daily_seasonality=False if conditional else daily,
            weekly_seasonality=pcfg.get("weekly_seasonality", 4),
            yearly_seasonality=pcfg.get("yearly_seasonality", 8) if (y.index.max() - y.index.min()).days >= 365 else False,
            seasonality_mode=pcfg.get("seasonality_mode", "additive"),
            changepoint_prior_scale=pcfg.get("changepoint_prior_scale", 0.05),
            holidays_prior_scale=pcfg.get("holidays_prior_scale", 10.0),
            holidays=holiday_table(years, history.holiday_states),
            interval_width=pcfg.get("interval_width", 0.9),
            uncertainty_samples=pcfg.get("uncertainty_samples", 300),
        )
        if conditional and daily:
            m.add_seasonality("daily_working", period=1, fourier_order=int(daily), condition_name="working_day")
            m.add_seasonality("daily_non_working", period=1, fourier_order=int(daily), condition_name="non_working_day")
        for r in self._regs:
            m.add_regressor(r)
        m.fit(df)
        self._m = m
        self.history_end = history.load.index.max()
        self.train_start = y.index.min()
        self.fit_info = {
            "train_hours": len(df),
            "regressors": self._regs,
            "conditional_daily": conditional,
            "daily_fourier": daily,
            "weekly_fourier": pcfg.get("weekly_seasonality"),
            "yearly_fourier": pcfg.get("yearly_seasonality"),
            "changepoint_prior_scale": pcfg.get("changepoint_prior_scale"),
            "interval_width": pcfg.get("interval_width"),
        }
        return self

    def _predict(self, future_idx: pd.DatetimeIndex, future_weather: pd.DataFrame) -> pd.DataFrame:
        weather = pd.concat([self._data.weather, future_weather[~future_weather.index.isin(self._data.weather.index)]]).sort_index()
        X = build_design(self._data, future_idx, weather, self.cfg, min_lag=None)
        fut = pd.DataFrame({"ds": future_idx})
        for r in self._regs:
            fut[r] = X[r].to_numpy()
        fut["working_day"] = X["is_working_day"].to_numpy().astype(bool)
        fut["non_working_day"] = ~fut["working_day"]
        fut = fut.ffill().bfill()
        fc = self._m.predict(fut).set_index("ds")
        return fc[["yhat", "yhat_lower", "yhat_upper"]].set_axis(future_idx)

    def __getstate__(self) -> dict[str, Any]:
        from prophet.serialize import model_to_json

        state = self.__dict__.copy()
        if "_m" in state:
            state["_m"] = model_to_json(state["_m"])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        from prophet.serialize import model_from_json

        if isinstance(state.get("_m"), str):
            state["_m"] = model_from_json(state["_m"])
        self.__dict__.update(state)
