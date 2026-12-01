"""National (SIN) forecast by aggregation of regional forecasts.

``L_BRA(t) = L_NOR(t) + L_NE(t) + L_SECO(t) + L_SUL(t)``. The ONS subsystems
are additive by construction (verified in preprocessing).

Interval aggregation: regional bounds are summed, which corresponds to
perfectly correlated regional errors (comonotonic). This is a **conservative
(wide)** interval; with independent errors it would be narrower. Weather
errors are spatially correlated across Brazil, so neither extreme is exact.
"""

from __future__ import annotations

import pandas as pd

from src.validation.metrics import compute_metrics


def aggregate_national(regional: pd.DataFrame, components: list[str], national_id: str = "BRA") -> pd.DataFrame:
    """Sum regional forecasts per timestamp; only timestamps with all components are kept."""
    r = regional[regional["series"].isin(components)]
    g = r.groupby("timestamp")
    complete = g["series"].nunique() == len(components)
    agg = g[["yhat", "yhat_lower", "yhat_upper"]].sum()[complete]
    meta = g[["origin", "horizon_h", "weather_mode"]].first()[complete]
    models = r.groupby("series")["model"].first().to_dict()
    out = agg.join(meta).reset_index()
    out.insert(0, "series", national_id)
    out["model"] = "aggregated(" + ",".join(f"{k}:{v}" for k, v in sorted(models.items())) + ")"
    out["requested_model"] = "aggregated"
    out["interval_method"] = "sum_of_bounds_comonotonic"
    return out


def coherence(direct: pd.DataFrame, aggregated: pd.DataFrame) -> dict[str, float]:
    """Difference between a direct national forecast and the aggregated one."""
    m = direct.merge(aggregated, on="timestamp", suffixes=("_direct", "_agg"))
    if m.empty:
        return {}
    diff = m["yhat_direct"] - m["yhat_agg"]
    res = compute_metrics(m.rename(columns={"yhat_agg": "y_true", "yhat_direct": "yhat"})[["y_true", "yhat"]])
    return {
        "hours": len(m),
        "mean_diff_mw": float(diff.mean()),
        "mean_abs_diff_pct": float(res.get("WAPE", float("nan"))),
        "max_abs_diff_mw": float(diff.abs().max()),
    }


def consolidated_table(regional: pd.DataFrame, national: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    """Wide table: timestamp x region label (central forecast)."""
    parts = [regional[["timestamp", "series", "yhat"]]]
    if national is not None and not national.empty:
        parts.append(national[["timestamp", "series", "yhat"]])
    both = pd.concat(parts)
    wide = both.pivot_table(index="timestamp", columns="series", values="yhat", aggfunc="first")
    order = [c for c in labels if c in wide.columns]
    return wide[order].rename(columns=labels).reset_index()
