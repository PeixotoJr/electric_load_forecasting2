"""ETL orchestration: download -> preprocessing -> features.

Data layers (under ``paths.data_dir``)::

    raw/        original files (ONS CSV, INMET ZIP + per-station parquet cache, BCB JSON)
    processed/  clean hourly load per series, clean station weather, zone weather, IBC-Br
    features/   design matrices per series (inspection / reuse)
    forecasts/  forecast outputs
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import Settings
from src.data import bcb, inmet, ons
from src.data.synthetic import generate_synthetic_raw
from src.features.engineering import SeriesData, feature_frame
from src.features.weather import impute_with_climatology
from src.preprocessing.cleaning import clean_load, clean_weather, interpolate_limited, validate_hourly_index
from src.preprocessing.regionalization import (
    aggregate_weather,
    apply_proxy_split,
    build_load_series,
    check_additivity,
    national_weather,
    station_weights,
)
from src.utils.date_utils import assert_fixed_offset
from src.utils.file_utils import read_parquet, save_parquet, write_json
from src.utils.logging_utils import get_logger

log = get_logger("data.pipeline")


def run_download(s: Settings) -> dict[str, Any]:
    """Fetch raw data (or generate synthetic raw data in synthetic mode)."""
    raw = s.layer("raw")
    years = s["data"]["years"]
    if s.is_synthetic:
        if (raw / "ons" / f"CURVA_CARGA_{years[-1]}.csv").exists():
            log.info("synthetic raw data already present in %s", raw)
            return {"mode": "synthetic", "generated": False}
        paths = generate_synthetic_raw(raw, s.stations, years, s["project"]["random_seed"])
        return {"mode": "synthetic", "generated": True, **{k: [str(p) for p in v] for k, v in paths.items()}}
    result = {
        "ons": [str(p) for p in ons.download_ons(years, raw, s.raw)],
        "inmet": [str(p) for p in inmet.download_inmet(years, raw, s.raw)],
        "bcb": str(bcb.download_ibcbr(years, raw, s.raw)),
    }
    log.info("download summary: %s", result)
    return result


def run_preprocessing(s: Settings) -> dict[str, Any]:
    """Parse, clean, regionalize and aggregate; persist processed layer and quality reports."""
    raw, proc = s.layer("raw"), s.layer("processed")
    tables = s.report_subdir("tables")
    years = s["data"]["years"]
    tz = s["project"]["timezone"]

    # ---- load ------------------------------------------------------------
    ons_long = ons.load_ons(years, raw)
    assert_fixed_offset(ons_long["timestamp"].min(), ons_long["timestamp"].max(), tz)
    geo = ons.audit_geography(ons_long)
    geo.to_csv(tables / "ons_geography_audit.csv", index=False)
    by_sub, load_q = clean_load(ons_long, s.raw)
    load_q.to_csv(tables / "load_data_quality.csv", index=False)
    load = build_load_series(by_sub, s.regions)
    load = apply_proxy_split(load, s.regions)
    additivity = check_additivity(load, s.regions)
    train_end = pd.Timestamp(s["split"]["train_end"])

    # ---- weather -----------------------------------------------------------
    variables = s["weather_aggregation"]["variables"]
    st = s.stations
    station_raw, availability = inmet.load_stations(st, years, raw, s["data"]["inmet"]["missing_sentinel"])
    availability.to_csv(tables / "station_availability.csv", index=False)
    station_clean, met_q = clean_weather(station_raw, s.raw, variables)
    met_q = met_q.merge(st[["station_id", "station_name", "region", "load_zone", "state", "weight"]], on="station_id", how="left")
    met_q.to_csv(s.reports_dir / "meteorological_data_quality.csv", index=False)
    temp_wide = station_clean.pivot(index="timestamp", columns="station_id", values="temp")
    weights = station_weights(st, s["weather_aggregation"]["method"], temp_wide, load, train_end)
    zones = list(s.regions["series"].keys())
    zone_w = aggregate_weather(station_clean, st, zones, variables, weights)
    zone_w["BRA"] = national_weather(zone_w, load, train_end)
    zcfg = s["preprocessing"]["weather"]
    zone_frames, zone_q = [], []
    for zone, df in zone_w.items():
        df = df.reindex(load.index)
        n_nan_before = int(df["temp"].isna().sum())
        for v in [c for c in df.columns if c != "n_stations"]:
            df[v], _ = interpolate_limited(df[v], zcfg["zone_max_interp_gap_hours"])
        df, imputed = impute_with_climatology(df, train_end)
        df["n_stations"] = df["n_stations"].fillna(0)
        df["weather_imputed"] = imputed
        zone_q.append(
            {
                "zone": zone,
                "hours": len(df),
                "temp_nan_after_aggregation": n_nan_before,
                "hours_imputed_climatology": int(imputed.sum()),
                "min_stations_any_hour": int(df["n_stations"].min()),
                "mean_stations": round(float(df["n_stations"].mean()), 2),
                "stations_configured": int(((st["load_zone"] == zone) & (st["weight"] > 0)).sum())
                if zone != "BRA"
                else int((st["weight"] > 0).sum()),
            }
        )
        zone_frames.append(df.assign(zone=zone).rename_axis("timestamp").reset_index())
    zone_weather = pd.concat(zone_frames, ignore_index=True)
    pd.DataFrame(zone_q).to_csv(tables / "zone_weather_quality.csv", index=False)
    pd.DataFrame({"station_id": weights.index, "effective_weight": weights.values}).to_csv(tables / "station_weights.csv", index=False)

    # ---- economic ----------------------------------------------------------
    ibc = bcb.load_ibcbr(raw, s.raw)

    # ---- persist -------------------------------------------------------------
    save_parquet(load, proc / "load_hourly.parquet")
    save_parquet(station_clean, proc / "weather_stations_clean.parquet")
    save_parquet(zone_weather, proc / "weather_zone.parquet")
    if ibc is not None:
        save_parquet(ibc, proc / "ibc_br_monthly.parquet")
    meta = {
        "data_label": s.data_label,
        "timestamp_convention": "tz-naive local time America/Sao_Paulo (UTC-03:00, no DST in period)",
        "load_index": validate_hourly_index(load.index),
        "series": list(load.columns),
        "additivity_check": additivity,
        "weather_aggregation_method": s["weather_aggregation"]["method"],
        "stations_configured": len(st),
        "station_years_found": int(availability["found"].sum()),
        "station_years_excluded_low_coverage": int((~met_q["included"]).sum()),
        "ibc_br_available": ibc is not None,
        "ibc_br_publication_lag_months": s["data"]["bcb"]["publication_lag_months"],
    }
    write_json(meta, proc / "preprocessing_metadata.json")
    log.info("preprocessing done: %s", {k: meta[k] for k in ("series", "station_years_found", "station_years_excluded_low_coverage")})
    return meta


def load_series_data(s: Settings) -> dict[str, SeriesData]:
    """Assemble :class:`SeriesData` objects from the processed layer."""
    proc = s.data_dir / "processed"
    load = read_parquet(proc / "load_hourly.parquet")
    zw = read_parquet(proc / "weather_zone.parquet")
    ibc = None
    ibc_path = proc / "ibc_br_monthly.parquet"
    if ibc_path.exists() and s["features"]["economic"]["enabled"]:
        df = pd.read_parquet(ibc_path)
        ibc = df.set_index("month")["ibc_br"]
    out = {}
    for sid in load.columns:
        if sid in s.regions["series"]:
            states = s.regions["series"][sid].get("holiday_states", [])
            zone = sid
        elif sid in s.regions.get("aggregate", {}):
            states, zone = [], sid
        else:  # proxy series share the source zone's weather
            zone = s.regions["proxy_split"]["source_series"]
            states = s.regions["series"][zone].get("holiday_states", [])
        w = zw[zw["zone"] == zone].set_index("timestamp").drop(columns="zone").sort_index()
        out[sid] = SeriesData(
            series_id=sid,
            load=load[sid],
            weather=w,
            holiday_states=states,
            ibc=ibc,
            ibc_lag_months=s["data"]["bcb"]["publication_lag_months"],
        )
    return out


def run_features(s: Settings) -> dict[str, Any]:
    """Build and persist the historical design matrix of every series."""
    feats = s.layer("features")
    data = load_series_data(s)
    summary = {}
    for sid, d in data.items():
        X = feature_frame(d, s.raw)
        save_parquet(X, feats / f"features_{sid}.parquet")
        summary[sid] = {"rows": len(X), "columns": X.shape[1], "target_nan": int(X["load"].isna().sum())}
    write_json(summary, feats / "features_summary.json")
    log.info("features built for %s", list(summary))
    return summary
