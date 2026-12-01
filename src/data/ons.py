"""ONS hourly load (dataset ``curva-carga-ho``).

File format (official, one CSV per year, ``;`` separated)::

    id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed
    N;NORTE;2023-01-01 00:00:00;6123.4

``din_instante`` is Brasilia local time. ``val_cargaenergiahomwmed`` is the
hourly average load in MWmed. The dataset is published by electrical
subsystem (N, NE, SE, S), not by geographic macroregion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.download import DownloadError, download_file
from src.utils.logging_utils import get_logger

log = get_logger("data.ons")

NAME_TO_ID = {"NORTE": "N", "NORDESTE": "NE", "SUDESTE": "SE", "SUDESTE/CENTRO-OESTE": "SE", "SUL": "S"}


def ons_file(raw_dir: Path, year: int) -> Path:
    return raw_dir / "ons" / f"CURVA_CARGA_{year}.csv"


def download_ons(years: list[int], raw_dir: Path, cfg: dict[str, Any]) -> list[Path]:
    """Download (or reuse cached) yearly ONS files. Missing years are logged, not fatal."""
    paths = []
    for year in years:
        url = cfg["data"]["ons"]["url_template"].format(year=year)
        try:
            paths.append(download_file(url, ons_file(raw_dir, year), cfg["data"]["http"], cfg["data"]["ons"]["min_file_bytes"]))
        except DownloadError as err:
            log.error("ONS %s unavailable: %s", year, err)
    return paths


def parse_ons_file(path: Path) -> pd.DataFrame:
    """Parse one ONS yearly file into long format ``timestamp, subsystem, load_mw``."""
    df = pd.read_csv(path, sep=";", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"din_instante", "val_cargaenergiahomwmed"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing ONS columns {missing}; found {list(df.columns)}")
    if "id_subsistema" in df.columns:
        sub = df["id_subsistema"].str.strip().str.upper()
    elif "nom_subsistema" in df.columns:
        sub = df["nom_subsistema"].str.strip().str.upper().map(NAME_TO_ID)
    else:
        raise ValueError(f"{path.name}: no subsystem column")
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df["din_instante"], errors="coerce"),
            "subsystem": sub,
            "load_mw": pd.to_numeric(df["val_cargaenergiahomwmed"].str.replace(",", ".", regex=False), errors="coerce"),
        }
    )
    n_bad = int(out["timestamp"].isna().sum())
    if n_bad:
        log.warning("%s: %d rows with unparseable timestamps dropped", path.name, n_bad)
    return out.dropna(subset=["timestamp", "subsystem"])


def load_ons(years: list[int], raw_dir: Path) -> pd.DataFrame:
    """Load all available yearly files into one long DataFrame."""
    frames = []
    for year in years:
        path = ons_file(raw_dir, year)
        if path.exists():
            frames.append(parse_ons_file(path))
        else:
            log.warning("ONS file missing for %s: %s", year, path)
    if not frames:
        raise FileNotFoundError(f"No ONS files found in {raw_dir / 'ons'}. Run --task download or place CURVA_CARGA_<year>.csv there.")
    return pd.concat(frames, ignore_index=True).sort_values(["subsystem", "timestamp"]).reset_index(drop=True)


def audit_geography(ons_long: pd.DataFrame) -> pd.DataFrame:
    """Describe the geographic units actually present in the ONS data."""
    rows = []
    for sub, g in ons_long.groupby("subsystem"):
        ts = g["timestamp"]
        diffs = ts.sort_values().diff().dropna()
        rows.append(
            {
                "subsystem": sub,
                "n_rows": len(g),
                "start": ts.min(),
                "end": ts.max(),
                "modal_step": diffs.mode().iloc[0] if len(diffs) else pd.NaT,
                "duplicates": int(ts.duplicated().sum()),
                "missing_values": int(g["load_mw"].isna().sum()),
                "mean_load_mw": float(g["load_mw"].mean()),
            }
        )
    return pd.DataFrame(rows)
