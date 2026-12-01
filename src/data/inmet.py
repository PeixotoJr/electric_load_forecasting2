"""INMET automatic-station hourly data (yearly ZIP packages).

Each ZIP (``https://portal.inmet.gov.br/uploads/dadoshistoricos/<year>.zip``)
contains one CSV per station, ``latin-1`` encoded, ``;`` separated, decimal
comma, with an 8-line metadata header::

    REGIAO:;SE
    UF:;SP
    ESTACAO:;SAO PAULO - MIRANTE
    CODIGO (WMO):;A701
    LATITUDE:;-23,49629
    LONGITUDE:;-46,62007
    ALTITUDE:;785,64
    DATA DE FUNDACAO:;24/07/06
    Data;Hora UTC;PRECIPITACAO TOTAL, HORARIO (mm);...

Timestamps are UTC; missing values are coded ``-9999``.
"""

from __future__ import annotations

import io
import unicodedata
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.download import DownloadError, download_file
from src.utils.date_utils import utc_to_local_naive
from src.utils.logging_utils import get_logger

log = get_logger("data.inmet")

# normalized-substring -> standard variable name (first match wins)
COLUMN_PATTERNS: list[tuple[str, str]] = [
    ("BULBO SECO", "temp"),
    ("TEMPERATURA MAXIMA NA HORA", "temp_max"),
    ("TEMPERATURA MINIMA NA HORA", "temp_min"),
    ("UMIDADE RELATIVA DO AR", "rh"),
    ("VENTO, VELOCIDADE", "wind"),
    ("PRESSAO ATMOSFERICA AO NIVEL", "pressure"),
    ("PRECIPITACAO TOTAL", "precip"),
]
VARIABLES = [v for _, v in COLUMN_PATTERNS]


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().upper().strip()


def inmet_zip(raw_dir: Path, year: int) -> Path:
    return raw_dir / "inmet" / f"{year}.zip"


def station_cache(raw_dir: Path, station_id: str, year: int) -> Path:
    return raw_dir / "inmet" / "stations" / f"{station_id}_{year}.parquet"


def download_inmet(years: list[int], raw_dir: Path, cfg: dict[str, Any]) -> list[Path]:
    paths = []
    for year in years:
        url = cfg["data"]["inmet"]["url_template"].format(year=year)
        try:
            paths.append(download_file(url, inmet_zip(raw_dir, year), cfg["data"]["http"], min_bytes=10_000))
        except DownloadError as err:
            log.error("INMET %s unavailable: %s", year, err)
    return paths


def parse_header(lines: list[str]) -> dict[str, str]:
    """Parse the 8-line metadata header into a dict."""
    meta: dict[str, str] = {}
    for line in lines:
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[_norm(key)] = value.strip().lstrip(";").strip()
    return meta


def parse_station_csv(content: bytes, sentinel: float = -9999) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse one INMET station CSV into hourly UTC data and header metadata."""
    text = content.decode("latin-1")
    lines = text.splitlines()
    header_end = next(i for i, ln in enumerate(lines) if _norm(ln).replace(" ", "").startswith("DATA;"))
    meta = parse_header(lines[:header_end])
    df = pd.read_csv(io.StringIO("\n".join(lines[header_end:])), sep=";", decimal=",", dtype=str)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    cols = {c: _norm(c) for c in df.columns}
    date_col = next(c for c, n in cols.items() if n.startswith("DATA"))
    hour_col = next(c for c, n in cols.items() if n.startswith("HORA"))
    out = pd.DataFrame(index=df.index)
    hour = df[hour_col].astype(str).str.replace(" UTC", "", regex=False).str.replace(":", "", regex=False).str.zfill(4)
    date = df[date_col].astype(str).str.replace("/", "-", regex=False)
    stamp = date + " " + hour.str[:2] + ":" + hour.str[2:]
    ts = pd.to_datetime(stamp, format="%Y-%m-%d %H:%M", errors="coerce")
    alt = ts.isna()
    if alt.any():
        ts.loc[alt] = pd.to_datetime(stamp[alt], format="%d-%m-%Y %H:%M", errors="coerce")
    out["timestamp_utc"] = ts
    for pattern, var in COLUMN_PATTERNS:
        match = next((c for c, n in cols.items() if pattern in n), None)
        if match is None:
            out[var] = np.nan
            continue
        values = pd.to_numeric(df[match].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        out[var] = values.where(values != sentinel)
    out = out.dropna(subset=["timestamp_utc"])
    return out, meta


def extract_station_year(zip_path: Path, station_id: str, sentinel: float = -9999) -> tuple[pd.DataFrame, dict[str, str]] | None:
    """Extract one station from a yearly ZIP; returns None if the station is absent."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if f"_{station_id}_" in n.upper() and n.upper().endswith(".CSV")]
        if not names:
            return None
        return parse_station_csv(zf.read(names[0]), sentinel)


def list_zip_stations(zip_path: Path) -> pd.DataFrame:
    """Return header metadata of every station in a yearly ZIP (for station selection audits)."""
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.upper().endswith(".CSV"):
                continue
            with zf.open(name) as fh:
                head = [fh.readline().decode("latin-1") for _ in range(8)]
            meta = parse_header(head)
            meta["file"] = name
            rows.append(meta)
    return pd.DataFrame(rows)


def load_stations(stations: pd.DataFrame, years: list[int], raw_dir: Path, sentinel: float = -9999) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all configured stations for all years.

    Returns ``(data, availability)`` where ``data`` is long format with a
    local-time ``timestamp`` column and ``availability`` lists which
    station-years were found.
    """
    frames, avail = [], []
    for year in years:
        zpath = inmet_zip(raw_dir, year)
        for sid in stations["station_id"]:
            cache = station_cache(raw_dir, sid, year)
            if cache.exists():
                df = pd.read_parquet(cache)
                found = True
            elif zpath.exists():
                res = extract_station_year(zpath, sid, sentinel)
                found = res is not None
                if found:
                    df = res[0]
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(cache)
            else:
                found = False
            avail.append({"station_id": sid, "year": year, "found": found})
            if not found:
                continue
            df = df.copy()
            df["station_id"] = sid
            frames.append(df)
    availability = pd.DataFrame(avail)
    if not frames:
        raise FileNotFoundError(f"No INMET station data found under {raw_dir / 'inmet'}. Run --task download or place <year>.zip there.")
    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = utc_to_local_naive(data["timestamp_utc"])
    missing = availability[~availability["found"]]
    if len(missing):
        log.warning(
            "%d station-years not found in INMET packages: %s", len(missing), missing[["station_id", "year"]].to_dict("records")[:10]
        )
    return data.drop(columns="timestamp_utc"), availability
