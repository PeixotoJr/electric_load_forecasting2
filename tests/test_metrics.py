"""Metric implementations against hand-computed values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import metrics as M


def test_point_metrics():
    y = np.array([100.0, 200.0, 300.0])
    p = np.array([110.0, 190.0, 330.0])
    assert M.mae(y, p) == pytest.approx(50 / 3)
    assert M.rmse(y, p) == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert M.wape(y, p) == pytest.approx(100 * 50 / 600)
    assert M.mape(y, p) == pytest.approx(100 * np.mean([0.1, 0.05, 0.1]))
    assert M.bias(y, p) == pytest.approx(10.0)
    assert M.bias_pct(y, p) == pytest.approx(100 * 30 / 600)
    assert M.nrmse(y, p) == pytest.approx(100 * M.rmse(y, p) / 200)


def test_mape_ignores_zero_actuals_and_wape_handles_zero_sum():
    assert M.mape(np.array([0.0, 100.0]), np.array([5.0, 110.0])) == pytest.approx(10.0)
    assert np.isnan(M.wape(np.zeros(3), np.ones(3)))


def test_coverage_and_peak_errors():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert M.coverage(y, y - 1, y + 1) == 100.0
    assert M.coverage(y, y + 0.5, y + 1) == 0.0
    ts = pd.date_range("2024-01-01", periods=24, freq="h")
    yt = np.r_[np.ones(18), 10.0, np.ones(5)]
    yp = np.r_[np.ones(20), 12.0, np.ones(3)]
    pe, timing = M.peak_errors(pd.DataFrame({"timestamp": ts, "y_true": yt, "yhat": yp}))
    assert pe == pytest.approx(20.0) and timing == pytest.approx(2.0)


def test_compute_and_grouped_metrics():
    df = pd.DataFrame({"g": ["a", "a", "b"], "y_true": [1.0, 2.0, 3.0], "yhat": [1.0, 2.0, np.nan]})
    out = M.grouped_metrics(df, ["g"])
    assert out.loc[out["g"] == "a", "MAE"].iloc[0] == 0.0
    assert out.loc[out["g"] == "b", "n"].iloc[0] == 0
