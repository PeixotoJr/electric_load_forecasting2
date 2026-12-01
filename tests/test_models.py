"""Model training, prediction contract, leakage guard and persistence."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.features.weather import weather_scenario
from src.models import make_model
from src.models.base import Forecaster, LeakageError
from src.utils.date_utils import future_index


def _fast_cfg(settings):
    cfg = copy.deepcopy(settings.raw)
    cfg["models"]["gbm"]["max_iter"] = 40
    cfg["models"]["prophet"].update({"train_window_hours": 24 * 35, "uncertainty_samples": 50, "yearly_seasonality": False})
    cfg["models"]["sarimax"].update(
        {"train_window_hours": 24 * 21, "maxiter": 15, "candidates": [{"order": [1, 0, 0], "seasonal_order": [1, 0, 0, 24]}]}
    )
    return cfg


def _check(pred: pd.DataFrame, fidx: pd.DatetimeIndex) -> None:
    assert pred.index.equals(fidx)
    assert list(pred.columns) == ["yhat", "yhat_lower", "yhat_upper"]
    assert pred["yhat"].notna().all()
    assert (pred["yhat"] >= 0).all()  # no negative load
    assert (pred["yhat_lower"] <= pred["yhat"] + 1e-6).all() and (pred["yhat"] <= pred["yhat_upper"] + 1e-6).all()


@pytest.mark.parametrize("name", ["persistence_24", "persistence_168", "gbm", "prophet", "sarimax"])
def test_fit_predict_contract(name, toy_series, settings):
    cfg = _fast_cfg(settings)
    origin = toy_series.load.index[24 * 42]
    hist = toy_series.history(origin)
    fidx = future_index(origin, 168)
    model = make_model(name, cfg, "SECO", {}).fit(hist, [24, 168])
    pred = model.predict(fidx, weather_scenario(toy_series.weather, origin, fidx, "climatology"))
    _check(pred, fidx)
    truth = toy_series.load.reindex(fidx)
    wape = 100 * (pred["yhat"] - truth).abs().sum() / truth.sum()
    assert wape < 15, f"{name} WAPE {wape:.1f}% on a clean toy series"
    with pytest.raises(LeakageError):
        model.predict(future_index(origin - pd.Timedelta(hours=5), 24))


def test_persistence_is_exact_seasonal_naive(toy_series, settings):
    origin = toy_series.load.index[24 * 30]
    m = make_model("persistence_168", settings.raw, "SECO").fit(toy_series.history(origin), [168])
    fidx = future_index(origin, 336)
    p = m.predict(fidx)
    src = toy_series.load.reindex(fidx - pd.Timedelta(hours=168))
    assert np.allclose(p["yhat"].iloc[:168], src.iloc[:168])
    assert np.allclose(p["yhat"].iloc[168:], p["yhat"].iloc[:168])  # repeats last observed week


def test_gbm_horizon_buckets_use_only_known_load(toy_series, settings):
    cfg = _fast_cfg(settings)
    origin = toy_series.load.index[24 * 42]
    m = make_model("gbm", cfg, "SECO").fit(toy_series.history(origin), [24, 168])
    assert "load_lag_24" in m._cols[24] and "load_lag_24" not in m._cols[168]
    assert all(not c.startswith("load_lag_") or int(c.split("_")[-1]) >= 168 for c in m._cols[168])


def test_model_persistence_roundtrip(tmp_path, toy_series, settings):
    cfg = _fast_cfg(settings)
    origin = toy_series.load.index[24 * 42]
    fidx = future_index(origin, 48)
    w = weather_scenario(toy_series.weather, origin, fidx, "climatology")
    for name in ("persistence_24", "gbm", "prophet", "sarimax"):
        m = make_model(name, cfg, "SECO").fit(toy_series.history(origin), [48])
        path = m.save(tmp_path / f"{name}.pkl")
        loaded = Forecaster.load(path)
        pd.testing.assert_frame_equal(m.predict(fidx, w)[["yhat"]], loaded.predict(fidx, w)[["yhat"]], check_exact=False, rtol=1e-6)


def test_sarimax_order_cache_and_horizon_limit(toy_series, settings):
    cfg = _fast_cfg(settings)
    origin = toy_series.load.index[24 * 42]
    cache: dict = {}
    m = make_model("sarimax", cfg, "SECO", cache).fit(toy_series.history(origin), [24])
    assert cache["sarimax_orders"]["SECO"] == ((1, 0, 0), (1, 0, 0, 24))
    assert np.isfinite(m.fit_info["aic"])
    with pytest.raises(ValueError):
        m.predict(future_index(origin, 5000))
