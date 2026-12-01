"""Ten-year strategic projection (preserved from the original notebook).

Method (unchanged, now applied to every series and parameterized):
anchor = mean load of ``anchor_years`` (neutralizes single-year weather
anomalies); annual growth = (1 + gdp * elasticity) * (1 + structural) - 1;
value(year) = anchor * (1 + growth) ** (year - last_anchor_year).

This is a scenario projection, not a statistical forecast: it has no
prediction interval and its assumptions (elasticity, structural factor, GDP
paths) are inputs, not estimates.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def decennial_projection(load: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    lt = cfg["long_term"]
    years = sorted(set(lt["anchor_years"]) & set(load.index.year))
    if not years:
        raise ValueError("no anchor years available in the data")
    rows = []
    for sid in load.columns:
        annual = load[sid].groupby(load.index.year).mean()
        anchor = float(annual.loc[years].mean())
        for scen, gdp in lt["scenarios"].items():
            growth = (1 + gdp * lt["gdp_elasticity"]) * (1 + lt["structural_growth"]) - 1
            for y in range(int(lt["start_year"]), int(lt["end_year"]) + 1):
                rows.append(
                    {
                        "series": sid,
                        "scenario": scen,
                        "gdp_growth": gdp,
                        "annual_growth": growth,
                        "year": y,
                        "anchor_mwmed": anchor,
                        "anchor_years": ",".join(map(str, years)),
                        "projected_mwmed": anchor * (1 + growth) ** (y - max(years)),
                    }
                )
    return pd.DataFrame(rows)
