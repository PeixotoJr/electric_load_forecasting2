"""Build modeled load series and regional weather from subsystem/station data.

Load: the four ONS subsystems are mapped to series NOR, NE, SECO, SUL as
declared in ``config/regions.yaml``; BRA is their sum. SE and CO are only
produced through the optional, explicitly labeled proxy split.

Weather: stations are grouped by ``load_zone`` (the ONS subsystem whose load
they represent, which can differ from their geographic region) and combined
hour by hour with weights renormalized over the stations available at that
hour.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging_utils import get_logger

log = get_logger("preprocessing.regionalization")


def build_load_series(load_by_sub: pd.DataFrame, regions: dict[str, Any]) -> pd.DataFrame:
    """Map subsystem columns to series IDs and add aggregates (BRA)."""
    out = pd.DataFrame(index=load_by_sub.index)
    for sid, spec in regions["series"].items():
        cols = [c for c in spec["ons_subsystem_ids"] if c in load_by_sub.columns]
        if not cols:
            log.error("series %s: none of %s present in ONS data", sid, spec["ons_subsystem_ids"])
            out[sid] = np.nan
            continue
        out[sid] = load_by_sub[cols].sum(axis=1, min_count=len(cols))
    for aid, spec in regions.get("aggregate", {}).items():
        comps = spec["components"]
        out[aid] = out[comps].sum(axis=1, min_count=len(comps))  # NaN if any component missing
    return out


def check_additivity(load: pd.DataFrame, regions: dict[str, Any]) -> dict[str, Any]:
    """Verify that aggregates equal the sum of their components wherever defined."""
    result = {}
    for aid, spec in regions.get("aggregate", {}).items():
        both = load[[aid, *spec["components"]]].dropna()
        diff = (both[aid] - both[spec["components"]].sum(axis=1)).abs()
        result[aid] = {"rows_checked": len(both), "max_abs_diff": float(diff.max()) if len(diff) else 0.0}
    return result


def apply_proxy_split(load: pd.DataFrame, regions: dict[str, Any]) -> pd.DataFrame:
    """Optionally derive SE and CO from SECO with constant documented shares."""
    proxy = regions.get("proxy_split", {})
    if not proxy.get("enabled"):
        return load
    shares = proxy.get("shares") or {}
    if any(v is None for v in shares.values()) or not proxy.get("source"):
        raise ValueError("proxy_split.enabled=true requires numeric shares and a citable `source` in regions.yaml")
    total = sum(shares.values())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"proxy_split shares must sum to 1 (got {total})")
    out = load.copy()
    for rid, share in shares.items():
        out[rid] = out[proxy["source_series"]] * share
    log.warning("PROXY split applied to %s (constant shares from %s)", proxy["source_series"], proxy["source"])
    return out


def station_weights(
    stations: pd.DataFrame,
    method: str,
    temp_wide: pd.DataFrame | None = None,
    load: pd.DataFrame | None = None,
    train_end: pd.Timestamp | None = None,
) -> pd.Series:
    """Per-station weights.

    - ``mean``: equal weights for every active station with weight > 0.
    - ``weighted``: the configured prior ``weight`` column.
    - ``load_correlation``: prior weight x (0.25 + |corr(daily temp, daily load)|)
      estimated on the training period only (no look-ahead).
    """
    base = stations.set_index("station_id")["weight"].astype(float)
    if method == "mean":
        return (base > 0).astype(float)
    if method == "weighted":
        return base
    if method == "load_correlation":
        if temp_wide is None or load is None or train_end is None:
            raise ValueError("load_correlation weighting needs temperatures, load and train_end")
        w = base.copy()
        tw = temp_wide.loc[:train_end].resample("D").mean()
        for sid, zone in stations.set_index("station_id")["load_zone"].items():
            if base[sid] <= 0 or sid not in tw or zone not in load:
                continue
            ld = load[zone].loc[:train_end].resample("D").mean()
            corr = tw[sid].corr(ld)
            w[sid] = base[sid] * (0.25 + (abs(corr) if np.isfinite(corr) else 0.0))
        return w
    raise ValueError(f"Unknown weather aggregation method: {method}")


def _weighted(values: pd.DataFrame, weights: pd.Series) -> pd.Series:
    w = weights.reindex(values.columns).fillna(0.0).to_numpy()
    x = values.to_numpy(dtype=float)
    mask = ~np.isnan(x) & (w > 0)
    wsum = (mask * w).sum(axis=1)
    num = np.where(mask, x, 0.0) @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.where(wsum > 0, num / wsum, np.nan)
    return pd.Series(res, index=values.index)


def aggregate_weather(
    weather_long: pd.DataFrame,
    stations: pd.DataFrame,
    zones: list[str],
    variables: list[str],
    weights: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Aggregate station data into one hourly weather frame per load zone."""
    wide = {v: weather_long.pivot(index="timestamp", columns="station_id", values=v) for v in variables}
    out: dict[str, pd.DataFrame] = {}
    for zone in zones:
        sids = [s for s in stations.loc[stations["load_zone"] == zone, "station_id"] if s in wide["temp"].columns and weights.get(s, 0) > 0]
        if not sids:
            log.error("zone %s has no usable stations", zone)
            continue
        zw = weights[sids]
        df = pd.DataFrame({v: _weighted(wide[v][sids], zw) for v in variables})
        t = wide["temp"][sids]
        df["temp_std"] = t.std(axis=1, ddof=0)
        df["temp_station_max"] = t.max(axis=1)
        df["temp_station_min"] = t.min(axis=1)
        df["n_stations"] = t.notna().sum(axis=1)
        df.index.name = "timestamp"
        out[zone] = df
    return out


def national_weather(zone_weather: dict[str, pd.DataFrame], load: pd.DataFrame, train_end: pd.Timestamp) -> pd.DataFrame:
    """Load-weighted national weather (weights = mean training-period load per zone)."""
    zones = [z for z in zone_weather if z in load.columns]
    w = load.loc[:train_end, zones].mean()
    w = w / w.sum()
    cols = [c for c in zone_weather[zones[0]].columns if c != "n_stations"]
    idx = zone_weather[zones[0]].index
    for z in zones[1:]:
        idx = idx.union(zone_weather[z].index)
    out = pd.DataFrame(index=idx)
    for c in cols:
        frame = pd.DataFrame({z: zone_weather[z][c].reindex(idx) for z in zones})
        out[c] = _weighted(frame, w)
    out["n_stations"] = sum(zone_weather[z]["n_stations"].reindex(idx).fillna(0) for z in zones)
    out.index.name = "timestamp"
    return out
