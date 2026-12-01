"""Feature engineering: time-based lags, horizon-safe lags, no leakage, calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineering import build_design, economic_features, load_features
from src.features.weather import climatology, weather_scenario
from src.preprocessing.cleaning import interpolate_limited, mad_outliers, validate_hourly_index
from src.preprocessing.time_features import calendar_features


def test_lags_are_time_based_even_with_missing_rows():
    idx = pd.date_range("2024-01-01", periods=72, freq="h")
    s = pd.Series(np.arange(72, dtype=float), index=idx).drop(idx[30:33])  # rows missing
    f = load_features(s, idx, lags=[24], windows=[], min_lag=24)
    assert f.loc[idx[50], "load_lag_24"] == 26.0  # value 24 hours earlier, not 24 rows earlier
    assert np.isnan(f.loc[idx[55], "load_lag_24"])  # 24h earlier was a missing hour


def test_min_lag_excludes_short_lags_and_shifts_rolling():
    idx = pd.date_range("2024-01-01", periods=400, freq="h")
    s = pd.Series(np.arange(400, dtype=float), index=idx)
    f = load_features(s, idx, lags=[1, 24, 48, 168], windows=[24], min_lag=48)
    assert "load_lag_1" not in f and "load_lag_24" not in f and "load_lag_48" in f
    t = idx[300]
    assert f.loc[t, "load_roll24_max"] == s.loc[t - pd.Timedelta(hours=48)]


def test_design_does_not_use_future_load(toy_series, settings):
    origin = toy_series.load.index[24 * 35]
    hist = toy_series.history(origin)
    fidx = pd.date_range(origin, periods=48, freq="h")
    w = weather_scenario(toy_series.weather, origin, fidx, "climatology")
    weather = pd.concat([hist.weather, w])
    X1 = build_design(hist, fidx, weather, settings.raw, min_lag=48)
    perturbed = toy_series.load.copy()
    perturbed.loc[origin:] *= 3  # change everything at/after the origin
    hist2 = type(toy_series)(**{**toy_series.__dict__, "load": perturbed}).history(origin)
    X2 = build_design(hist2, fidx, weather, settings.raw, min_lag=48)
    pd.testing.assert_frame_equal(X1, X2)
    assert hist.load.index.max() < origin and hist.weather.index.max() < origin


def test_climatology_scenario_ignores_future_observations(toy_series):
    origin = toy_series.load.index[24 * 40]
    fidx = pd.date_range(origin, periods=72, freq="h")
    a = weather_scenario(toy_series.weather, origin, fidx, "climatology")
    w2 = toy_series.weather.copy()
    w2.loc[origin:, "temp"] += 15
    b = weather_scenario(w2, origin, fidx, "climatology")
    pd.testing.assert_frame_equal(a, b)
    oracle = weather_scenario(w2, origin, fidx, "oracle")
    assert (oracle["temp"] == w2["temp"].reindex(fidx)).all()


def test_climatology_fallback_levels():
    idx = pd.date_range("2024-01-01", periods=24 * 10, freq="h")
    hist = pd.DataFrame({"temp": np.tile(np.arange(24, dtype=float), 10)}, index=idx)
    fut = pd.date_range("2024-07-01", periods=24, freq="h")  # unseen week/month -> hour fallback
    c = climatology(hist, fut)
    assert c["temp"].tolist() == list(np.arange(24, dtype=float))


def test_economic_features_respect_publication_lag():
    ibc = pd.Series([100.0, 101.0, 102.0, 103.0], index=pd.date_range("2024-01-01", periods=4, freq="MS"))
    idx = pd.date_range("2024-03-01", "2024-06-30 23:00", freq="h")
    f = economic_features(idx, ibc, lag_months=2)
    assert f.loc["2024-03-15", "ibc_br"].iloc[0] == 100.0  # March uses January
    assert f.loc["2024-06-15", "ibc_br"].iloc[0] == 103.0  # June uses April (last known)


def test_history_drops_unpublished_ibc(toy_series):
    origin = pd.Timestamp("2024-02-15")
    hist = toy_series.history(origin)
    assert (hist.ibc.index + pd.DateOffset(months=2) <= origin).all()


def test_calendar_features_holidays_and_cycles():
    idx = pd.date_range("2024-07-08", "2024-07-10 23:00", freq="h")
    cal = calendar_features(idx, ["SP"])
    jul9 = cal.loc["2024-07-09"]
    assert jul9["is_holiday"].eq(0).all() and jul9["is_holiday_regional"].eq(1).all()  # SP state holiday
    sep = calendar_features(pd.date_range("2024-09-07", periods=24, freq="h"), [])
    assert sep["is_holiday"].eq(1).all()  # national holiday
    assert np.allclose(cal["sin_hour"] ** 2 + cal["cos_hour"] ** 2, 1)
    assert cal.loc["2024-07-08 00:00", "sin_hour"] == 0.0


def test_interpolation_limits_and_outliers():
    idx = pd.date_range("2024-01-01", periods=24 * 20, freq="h")
    base = 100 + 10 * np.sin(2 * np.pi * idx.hour / 24) + np.random.default_rng(0).normal(0, 0.2, len(idx))
    s = pd.Series(base, index=idx)
    s.iloc[100:102] = np.nan  # short gap
    s.iloc[200:210] = np.nan  # long gap
    filled, n = interpolate_limited(s, 3)
    assert n == 2 and filled.iloc[200:210].isna().all()
    spiky = pd.Series(base, index=idx)
    spiky.iloc[400] += 60
    spiky.iloc[24 * 15 : 24 * 16] *= 0.85  # holiday-like full-day shift must survive
    flags = mad_outliers(spiky, 168, 8.0)
    assert flags.iloc[400] and not flags.iloc[24 * 15 : 24 * 16].any()


def test_validate_hourly_index_counts_issues():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 01:00", "2024-01-01 03:00"])
    r = validate_hourly_index(idx)
    assert r["duplicates"] == 1 and r["missing_hours"] == 1 and r["expected_hours"] == 4
