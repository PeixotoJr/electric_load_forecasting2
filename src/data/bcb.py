"""Banco Central do Brasil — IBC-Br (SGS series 24364, seasonally adjusted).

Unlike the original notebook, no hard-coded fallback values are used: if the
API is unreachable and no cached file exists, economic features are disabled
and the decision is logged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.download import DownloadError, get_json
from src.utils.logging_utils import get_logger

log = get_logger("data.bcb")


def bcb_file(raw_dir: Path, series_id: int) -> Path:
    return raw_dir / "bcb" / f"sgs_{series_id}.json"


def download_ibcbr(years: list[int], raw_dir: Path, cfg: dict[str, Any]) -> Path | None:
    bcfg = cfg["data"]["bcb"]
    if not bcfg.get("enabled", True):
        return None
    path = bcb_file(raw_dir, bcfg["series_id"])
    if path.exists():
        log.info("cache hit: %s", path.name)
        return path
    # Include the year before the first year so that publication-lagged values exist.
    start = f"01/01/{min(years) - 1}"
    end = f"31/12/{max(years)}"
    url = bcfg["url_template"].format(series=bcfg["series_id"], start=start, end=end)
    try:
        payload = get_json(url, cfg["data"]["http"])
    except DownloadError as err:
        log.error("IBC-Br unavailable: %s", err)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def parse_ibcbr(path: Path) -> pd.DataFrame:
    """Parse the SGS JSON (``[{"data": "01/01/2023", "valor": "138.3"}, ...]``)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(payload)
    df["month"] = pd.to_datetime(df["data"], format="%d/%m/%Y").dt.to_period("M").dt.to_timestamp()
    df["ibc_br"] = pd.to_numeric(df["valor"], errors="coerce")
    return df[["month", "ibc_br"]].dropna().sort_values("month").reset_index(drop=True)


def load_ibcbr(raw_dir: Path, cfg: dict[str, Any]) -> pd.DataFrame | None:
    bcfg = cfg["data"]["bcb"]
    if not bcfg.get("enabled", True):
        return None
    path = bcb_file(raw_dir, bcfg["series_id"])
    if not path.exists():
        log.warning("IBC-Br file not found (%s); economic features will be disabled.", path)
        return None
    return parse_ibcbr(path)
