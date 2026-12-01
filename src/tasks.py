"""Task orchestration used by the CLI (``python -m src.main --task ...``)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from src.config import Settings
from src.data.pipeline import load_series_data, run_download, run_features, run_preprocessing
from src.features.engineering import SeriesData
from src.forecasting.brazil_forecast import aggregate_national, coherence, consolidated_table
from src.forecasting.long_term import decennial_projection
from src.forecasting.regional_forecast import forecast_summary, run_regional_forecasts
from src.models import MODEL_NAMES, make_model
from src.models.model_selection import persist_model, ranking_by_horizon, select_champions, selection_table
from src.utils.file_utils import read_json, read_parquet, save_parquet, write_json
from src.utils.logging_utils import get_logger
from src.validation.backtesting import aggregated_vs_direct, cumulative_horizon_metrics, detailed_metrics, run_backtest

log = get_logger("tasks")


# ---------------------------------------------------------------- helpers
def resolve_series(s: Settings, region: str | None) -> list[str]:
    """Translate a CLI region ID into modeled series IDs."""
    if region in (None, "all", "ALL"):
        return s.all_series
    region = region.upper()
    if region in s.all_series:
        return [region]
    out = s.regions.get("output_regions", {}).get(region)
    if out is not None:
        if out.get("series"):
            return [out["series"]]
        proxy = s.regions.get("proxy_split", {})
        if proxy.get("enabled") and region in (proxy.get("shares") or {}):
            return [region]
        raise ValueError(
            f"Region {region} ({out['label']}) is not available: ONS publishes Sudeste and Centro-Oeste as one subsystem (SE/CO). "
            "Use --region SECO, or enable a documented proxy_split in config/regions.yaml."
        )
    raise ValueError(f"Unknown region {region}. Use one of {s.all_series + ['SE', 'CO', 'all']}")


def resolve_models(model: str | None, default: list[str]) -> list[str]:
    if model in (None, "all"):
        return default
    if model == "baseline":
        return ["persistence_24", "persistence_168"]
    if model != "champion" and model not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model}. Use one of {MODEL_NAMES + ['baseline', 'champion', 'all']}")
    return [model]


def _clip(data: dict[str, SeriesData], start: str | None, end: str | None) -> dict[str, SeriesData]:
    if not start and not end:
        return data
    out = {}
    for k, d in data.items():
        a = pd.Timestamp(start) if start else d.load.index.min()
        b = pd.Timestamp(end) if end else d.load.index.max()
        out[k] = replace(d, load=d.load.loc[a:b], weather=d.weather.loc[a - pd.Timedelta(hours=48) : b])
    return out


# ---------------------------------------------------------------- tasks
def task_download(s: Settings, **_: Any) -> dict[str, Any]:
    return run_download(s)


def task_preprocessing(s: Settings, **_: Any) -> dict[str, Any]:
    return run_preprocessing(s)


def task_features(s: Settings, **_: Any) -> dict[str, Any]:
    return run_features(s)


def task_train(
    s: Settings, region: str | None = None, model: str | None = None, start: str | None = None, end: str | None = None, **_: Any
) -> dict[str, Any]:
    """Fit final models on all history (up to --end) and persist them with metadata."""
    data = _clip(load_series_data(s), start, end)
    series = resolve_series(s, region)
    models = resolve_models(model, s["backtesting"]["models"])
    if models == ["champion"]:
        champs = read_json(s.reports_dir / "metrics" / "champions.json")
        pairs = [(sid, champs[sid]["model"]) for sid in series if sid in champs]
    else:
        pairs = [(sid, m) for sid in series for m in models]
    horizons = sorted({int(h) for h in s["backtesting"]["horizons_hours"]} | {int(h) for h in s["forecast"]["horizons_hours"]})
    registry_path = s.report_subdir("tables") / "model_registry.json"
    registry = read_json(registry_path) if registry_path.exists() else []
    cache: dict[str, Any] = {}
    for sid, m in pairs:
        d = data[sid]
        hist = d.history(d.end + pd.Timedelta(hours=1))
        fitted = make_model(m, s.raw, sid, cache).fit(hist, horizons)
        meta = persist_model(fitted, s, s.data_label)
        registry = [r for r in registry if not (r["series"] == sid and r["model_type"] == fitted.name)] + [meta]
        log.info("trained and saved %s/%s (%s -> %s)", sid, m, meta["training_start"], meta["training_end"])
    write_json(registry, registry_path)
    return {"trained": len(pairs)}


def task_backtesting(
    s: Settings, region: str | None = None, model: str | None = None, start: str | None = None, end: str | None = None, **_: Any
) -> dict[str, Any]:
    """Validation + test backtests, metrics, aggregation check and champion selection."""
    data = load_series_data(s)
    series = resolve_series(s, region) if region else s["backtesting"]["series"]
    models = resolve_models(model, s["backtesting"]["models"])
    if start or end:  # override the test window from the CLI
        tp = s.raw["backtesting"]["periods"]["test"]
        tp["start"], tp["end"] = start or tp["start"], end or tp["end"]
    mdir = s.report_subdir("metrics")
    frames = [run_backtest(s, data, period, series, models) for period in s["backtesting"]["periods"]]
    bt = pd.concat(frames, ignore_index=True)
    save_parquet(bt, mdir / "backtest_predictions.parquet")
    horizons = [int(h) for h in s["backtesting"]["horizons_hours"]]
    hm = cumulative_horizon_metrics(bt, horizons)
    hm.to_csv(mdir / "metrics_by_horizon.csv", index=False)
    states = {sid: s.regions["series"].get(sid, {}).get("holiday_states", []) for sid in series}
    det = detailed_metrics(bt, data, pd.Timestamp(s["split"]["train_end"]), states)
    for name, df in det.items():
        df.to_csv(mdir / f"metrics_{name}.csv", index=False)
    comps = s.regions["aggregate"]["BRA"]["components"]
    if set(comps) <= set(series) and "BRA" in series:
        aggregated_vs_direct(bt, comps).to_csv(mdir / "national_aggregated_vs_direct.csv", index=False)
    ranking_by_horizon(hm).to_csv(mdir / "model_ranking_by_horizon.csv", index=False)
    sel = selection_table(hm, det["by_origin"], bt, s)
    sel.to_csv(mdir / "model_selection_scores.csv", index=False)
    champs = select_champions(sel)
    write_json(champs, mdir / "champions.json")
    log.info("champions: %s", {k: v["model"] for k, v in champs.items()})
    return {"rows": len(bt), "champions": {k: v["model"] for k, v in champs.items()}}


def task_forecast(
    s: Settings,
    region: str | None = None,
    model: str | None = None,
    horizon: int | None = None,
    start: str | None = None,
    end: str | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Regional forecasts + national aggregation + consolidated table."""
    data = _clip(load_series_data(s), start, end)
    horizon = int(horizon or s["forecast"]["default_horizon_hours"])
    targets = resolve_series(s, region)
    comps = s.regions["aggregate"]["BRA"]["components"]
    want_bra = "BRA" in targets
    regional_series = sorted(set([t for t in targets if t != "BRA"]) | (set(comps) if want_bra else set()), key=s.all_series.index)
    models = resolve_models(model, ["persistence_24", "persistence_168", "gbm", "prophet", "sarimax", "champion"])
    fc = run_regional_forecasts(s, data, regional_series, models, horizon)
    if want_bra:
        fc = pd.concat([fc, run_regional_forecasts(s, data, ["BRA"], models, horizon).assign(series="BRA_direct")], ignore_index=True)
    out_dir, rep_dir = s.layer("forecasts"), s.report_subdir("forecasts")
    result: dict[str, Any] = {"summary": forecast_summary(fc)}
    national = pd.DataFrame()
    if want_bra:
        key = "champion" if "champion" in models else models[0]
        base = fc[(fc["requested_model"] == key) & fc["series"].isin(comps)]
        national = aggregate_national(base, comps)
        direct = fc[(fc["series"] == "BRA_direct") & (fc["requested_model"] == key)]
        result["national_coherence"] = coherence(direct, national)
        save_parquet(national, out_dir / f"forecast_BRA_aggregated_{horizon}h.parquet")
        national.to_csv(rep_dir / f"forecast_BRA_aggregated_{horizon}h.csv", index=False)
    save_parquet(fc, out_dir / f"forecast_regional_{horizon}h.parquet")
    fc.to_csv(rep_dir / f"forecast_regional_{horizon}h.csv", index=False)
    key = "champion" if "champion" in models else models[0]
    labels = {sid: s.regions["output_regions"].get(sid, {}).get("label", sid) for sid in regional_series}
    labels["BRA"] = "Brasil"
    table = consolidated_table(fc[fc["requested_model"] == key], national, labels)
    table.to_csv(rep_dir / f"forecast_consolidated_{horizon}h.csv", index=False)
    save_parquet(table, out_dir / f"forecast_consolidated_{horizon}h.parquet")
    write_json(result, rep_dir / f"forecast_summary_{horizon}h.json")
    return result


def task_report(s: Settings, horizon: int | None = None, **_: Any) -> dict[str, Any]:
    """Figures, long-term projection and the consolidated Excel workbook."""
    from src.reporting.excel_report import build_excel
    from src.visualization import plots

    horizon = int(horizon or s["forecast"]["default_horizon_hours"])
    data = load_series_data(s)
    load = read_parquet(s.data_dir / "processed" / "load_hourly.parquet")
    lt = decennial_projection(load, s.raw)
    lt.to_csv(s.report_subdir("tables") / "long_term_projection.csv", index=False)
    figs = plots.make_all_figures(s, data, load, lt, horizon)
    xlsx = build_excel(s, lt, horizon)
    return {"figures": [str(f.name) for f in figs], "excel": str(xlsx)}


def task_pipeline(s: Settings, **kw: Any) -> dict[str, Any]:
    out = {}
    for name, fn in [
        ("download", task_download),
        ("preprocessing", task_preprocessing),
        ("features", task_features),
        ("backtesting", task_backtesting),
        ("train", task_train),
        ("forecast", task_forecast),
        ("report", task_report),
    ]:
        log.info("=== task %s ===", name)
        out[name] = fn(s, **kw)
    return out


TASKS = {
    "download": task_download,
    "preprocessing": task_preprocessing,
    "features": task_features,
    "train": task_train,
    "backtesting": task_backtesting,
    "forecast": task_forecast,
    "report": task_report,
    "pipeline": task_pipeline,
}
