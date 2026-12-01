"""Regional load mapping, national additivity and meteorological aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.regionalization import (
    aggregate_weather,
    apply_proxy_split,
    build_load_series,
    check_additivity,
    station_weights,
)


def _by_sub():
    idx = pd.date_range("2024-01-01", periods=4, freq="h")
    return pd.DataFrame({"N": [1.0, 1, 1, 1], "NE": [2.0, 2, 2, 2], "SE": [10.0, 10, np.nan, 10], "S": [3.0, 3, 3, 3]}, index=idx)


def test_build_load_series_maps_subsystems_and_sums_brazil(settings):
    load = build_load_series(_by_sub(), settings.regions)
    assert list(load.columns) == ["NOR", "NE", "SECO", "SUL", "BRA"]
    assert load["BRA"].iloc[0] == 16.0
    assert np.isnan(load["BRA"].iloc[2])  # never combine an incomplete set of regions
    assert check_additivity(load, settings.regions)["BRA"]["max_abs_diff"] == 0.0


def test_proxy_split_requires_documented_shares(settings):
    load = build_load_series(_by_sub(), settings.regions)
    assert apply_proxy_split(load, settings.regions).equals(load)  # disabled by default
    regions = {
        **settings.regions,
        "proxy_split": {"enabled": True, "source_series": "SECO", "shares": {"SE": None, "CO": None}, "source": None},
    }
    with pytest.raises(ValueError):
        apply_proxy_split(load, regions)
    regions["proxy_split"] = {"enabled": True, "source_series": "SECO", "shares": {"SE": 0.8, "CO": 0.2}, "source": "test"}
    out = apply_proxy_split(load, regions)
    assert out["SE"].iloc[0] == pytest.approx(8.0) and out["CO"].iloc[0] == pytest.approx(2.0)


def _stations():
    return pd.DataFrame(
        {"station_id": ["S1", "S2", "S3"], "load_zone": ["Z", "Z", "Z"], "weight": [3.0, 1.0, 0.0], "active": [True, True, False]}
    )


def test_weighted_aggregation_renormalizes_over_available_stations():
    idx = pd.date_range("2024-01-01", periods=2, freq="h")
    long = pd.DataFrame(
        {
            "timestamp": list(idx) * 3,
            "station_id": ["S1", "S1", "S2", "S2", "S3", "S3"],
            "temp": [30.0, np.nan, 20.0, 20.0, 99.0, 99.0],
        }
    )
    w = station_weights(_stations(), "weighted")
    out = aggregate_weather(long, _stations(), ["Z"], ["temp"], w)["Z"]
    assert out["temp"].iloc[0] == pytest.approx((3 * 30 + 1 * 20) / 4)  # S3 has weight 0
    assert out["temp"].iloc[1] == pytest.approx(20.0)  # S1 missing -> renormalized to S2
    assert out["n_stations"].tolist() == [2, 1]
    assert out["temp_std"].iloc[0] == pytest.approx(5.0)


def test_station_weight_methods():
    st = _stations()
    assert station_weights(st, "mean").tolist() == [1.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        station_weights(st, "load_correlation")
    with pytest.raises(ValueError):
        station_weights(st, "nonsense")


def test_station_config_has_at_least_five_stations_per_region(settings):
    st = settings.stations
    counts = st.groupby("region")["station_id"].nunique()
    assert set(counts.index) == {"NOR", "NE", "CO", "SE", "SUL"}
    assert (counts >= 5).all()
    assert len(st) >= 25 and st["station_id"].is_unique
    assert set(st["load_zone"]) == {"NOR", "NE", "SECO", "SUL"}
