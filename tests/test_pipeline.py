"""CLI and an end-to-end mini pipeline on synthetic data (offline, ~1-2 min)."""

from __future__ import annotations

import copy

import pandas as pd
import pytest
from openpyxl import load_workbook

from src.main import build_parser
from src.tasks import (
    resolve_models,
    resolve_series,
    task_backtesting,
    task_download,
    task_features,
    task_forecast,
    task_preprocessing,
    task_report,
    task_train,
)


def test_cli_parser_accepts_documented_examples():
    p = build_parser()
    a = p.parse_args(["--task", "forecast", "--region", "NE", "--model", "prophet", "--horizon", "168"])
    assert (a.task, a.region, a.model, a.horizon) == ("forecast", "NE", "prophet", 168)
    a = p.parse_args(["--task", "pipeline", "--synthetic"])
    assert a.synthetic
    with pytest.raises(SystemExit):
        p.parse_args(["--task", "nope"])


def test_resolve_series_and_models(settings):
    assert resolve_series(settings, "all") == ["NOR", "NE", "SECO", "SUL", "BRA"]
    assert resolve_series(settings, "SECO") == ["SECO"]
    for unavailable in ("SE", "CO"):
        with pytest.raises(ValueError, match="SE/CO"):
            resolve_series(settings, unavailable)
    assert resolve_models("baseline", []) == ["persistence_24", "persistence_168"]
    with pytest.raises(ValueError):
        resolve_models("xgboost", [])


@pytest.mark.slow
def test_end_to_end_synthetic(settings):
    cfg = copy.deepcopy(settings.raw)
    cfg["data"]["mode"] = "synthetic"
    cfg["data"]["years"] = [2023, 2024]
    cfg["split"]["train_end"] = "2023-12-31 23:00"
    cfg["backtesting"].update(
        {
            "horizons_hours": [24, 168],
            "models": ["persistence_168", "gbm"],
            "series": ["NOR", "NE", "SECO", "SUL", "BRA"],
            "periods": {
                "validation": {"start": "2024-05-06", "end": "2024-05-06", "n_origins": 1},
                "test": {"start": "2024-10-07", "end": "2024-10-07", "n_origins": 1},
            },
        }
    )
    cfg["model_selection"]["horizon_weights"] = {24: 0.5, 168: 0.5}
    cfg["models"]["gbm"]["max_iter"] = 40
    cfg["forecast"]["horizons_hours"] = [48]
    settings.raw = cfg
    settings.stations = settings.stations[
        settings.stations["station_id"].isin(["A101", "A201", "A401", "A301", "A701", "A001", "A801", "A807"])
    ].reset_index(drop=True)

    task_download(settings)
    meta = task_preprocessing(settings)
    assert meta["load_index"]["duplicates"] == 0 and meta["load_index"]["missing_hours"] == 0
    assert meta["additivity_check"]["BRA"]["max_abs_diff"] < 1e-6
    proc = settings.data_dir / "processed"
    load = pd.read_parquet(proc / "load_hourly.parquet")
    assert (load.dropna() > 0).all().all() and not load.index.duplicated().any()
    assert (settings.reports_dir / "meteorological_data_quality.csv").exists()
    task_features(settings)
    res = task_backtesting(settings)
    assert set(res["champions"]) == {"NOR", "NE", "SECO", "SUL", "BRA"}
    task_train(settings, model="champion")
    out = task_forecast(settings, region="BRA", model="champion", horizon=48)
    assert out["summary"]["horizon_h"] == 48 and "national_coherence" in out
    nat = pd.read_parquet(settings.data_dir / "forecasts" / "forecast_BRA_aggregated_48h.parquet")
    reg = pd.read_parquet(settings.data_dir / "forecasts" / "forecast_regional_48h.parquet")
    champ = reg[(reg["requested_model"] == "champion") & reg["series"].isin(["NOR", "NE", "SECO", "SUL"])]
    assert len(nat) == 48
    assert nat["yhat"].sum() == pytest.approx(champ["yhat"].sum())
    rep = task_report(settings, horizon=48)
    wb = load_workbook(rep["excel"], read_only=True)
    for sheet in [
        "Forecast",
        "Forecast_Regional",
        "Forecast_Brasil",
        "Metrics",
        "Model_Ranking",
        "Stations",
        "Data_Quality",
        "Model_Parameters",
        "Backtesting",
    ]:
        assert sheet in wb.sheetnames
    assert len(rep["figures"]) >= 8
