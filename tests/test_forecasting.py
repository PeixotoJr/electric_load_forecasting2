"""National aggregation, consolidated table, long-term projection, backtest leakage."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.forecasting.brazil_forecast import aggregate_national, coherence, consolidated_table
from src.forecasting.long_term import decennial_projection
from src.validation.backtesting import aggregated_vs_direct, cumulative_horizon_metrics, make_origins, run_backtest
from tests.conftest import make_toy_series


def _regional(ts):
    rows = []
    for sid, level in {"NOR": 1.0, "NE": 2.0, "SECO": 10.0, "SUL": 3.0}.items():
        rows.append(
            pd.DataFrame(
                {
                    "series": sid,
                    "model": "gbm",
                    "timestamp": ts,
                    "yhat": level,
                    "yhat_lower": level - 0.5,
                    "yhat_upper": level + 0.5,
                    "origin": ts[0],
                    "horizon_h": np.arange(1, len(ts) + 1),
                    "weather_mode": "scenario_climatology",
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_national_is_sum_of_regions_and_drops_incomplete_hours():
    ts = pd.date_range("2025-01-01", periods=5, freq="h")
    reg = _regional(ts)
    reg = reg[~((reg["series"] == "NE") & (reg["timestamp"] == ts[4]))]  # one region missing at last hour
    nat = aggregate_national(reg, ["NOR", "NE", "SECO", "SUL"])
    assert len(nat) == 4
    assert np.allclose(nat["yhat"], 16.0) and np.allclose(nat["yhat_lower"], 14.0) and np.allclose(nat["yhat_upper"], 18.0)
    direct = nat[["timestamp"]].assign(yhat=17.0)
    assert coherence(direct, nat)["mean_diff_mw"] == pytest.approx(1.0)
    table = consolidated_table(reg, nat, {"NOR": "Norte", "NE": "Nordeste", "SECO": "Sudeste/Centro-Oeste", "SUL": "Sul", "BRA": "Brasil"})
    assert list(table.columns) == ["timestamp", "Norte", "Nordeste", "Sudeste/Centro-Oeste", "Sul", "Brasil"]
    single = consolidated_table(reg[reg["series"] == "NE"], pd.DataFrame(), {"NE": "Nordeste"})  # region-only forecast
    assert list(single.columns) == ["timestamp", "Nordeste"]


def test_long_term_matches_original_notebook_formula(settings):
    idx = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")
    load = pd.DataFrame({"SECO": np.where(idx.year == 2023, 40000.0, np.where(idx.year == 2024, 43000.0, 46000.0))}, index=idx)
    lt = decennial_projection(load, settings.raw)
    ref = lt[(lt["scenario"] == "referencia") & (lt["year"] == 2035)]["projected_mwmed"].iloc[0]
    growth = (1 + 0.022 * 1.05) * (1 + 0.002) - 1
    assert ref == pytest.approx(43000.0 * (1 + growth) ** 10)


def test_make_origins_even_and_ordered():
    o = make_origins("2025-01-01", "2025-12-01", 4, hour=0)
    assert len(o) == 4 and o == sorted(o) and all(t.hour == 0 for t in o)


def test_backtest_never_trains_on_future(settings):
    cfg = copy.deepcopy(settings.raw)
    cfg["backtesting"]["horizons_hours"] = [24, 168]
    cfg["backtesting"]["weather_modes"] = ["oracle", "climatology"]
    cfg["backtesting"]["periods"] = {"test": {"start": "2024-02-12", "end": "2024-02-19", "n_origins": 2}}
    settings.raw = cfg
    data = {sid: make_toy_series(series_id=sid, seed=i) for i, sid in enumerate(["NOR", "NE", "SECO", "SUL"])}
    data["BRA"] = make_toy_series(series_id="BRA")
    data["BRA"].load = sum(data[s].load for s in ["NOR", "NE", "SECO", "SUL"])
    bt = run_backtest(settings, data, "test", list(data), ["persistence_168"])
    assert (bt["timestamp"] >= bt["origin"]).all()
    assert bt.groupby(["series", "origin", "weather_mode"])["horizon_h"].max().eq(168).all()
    # persistence ignores weather: both modes must be identical
    a = bt[bt["weather_mode"] == "oracle"]["yhat"].to_numpy()
    b = bt[bt["weather_mode"] == "climatology"]["yhat"].to_numpy()
    assert np.allclose(a, b)
    hm = cumulative_horizon_metrics(bt, [24, 168])
    assert set(hm["horizon_h"]) == {24, 168}
    avd = aggregated_vs_direct(bt, ["NOR", "NE", "SECO", "SUL"])
    assert avd["truth_additivity_max_abs_diff"].max() < 1e-6
