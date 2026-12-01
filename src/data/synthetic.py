"""Synthetic raw data in the official ONS / INMET / BCB file formats.

Purpose: exercise the *real* parsers, cleaning, regionalization, models and
reports end to end when the official sources are unreachable (e.g. CI, or a
sandbox without network). Generated values are physically plausible but
**not real**; every report built from them is labeled SYNTHETIC.

Deliberate data defects are injected so that quality controls are tested:
missing hours, short and long gaps, duplicated rows, ``-9999`` sentinels,
out-of-range values, spikes and a missing station-year.
"""

from __future__ import annotations

import io
import json
import zipfile
import zlib
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from src.utils.logging_utils import get_logger

log = get_logger("data.synthetic")

SUBSYSTEMS = {  # id: (name, base MW, cooling MW/degC, daily-shape peak hour)
    "N": ("NORTE", 7600.0, 90.0, 15),
    "NE": ("NORDESTE", 12600.0, 160.0, 15),
    "SE": ("SUDESTE", 43000.0, 650.0, 15),
    "S": ("SUL", 13200.0, 230.0, 15),
}
ZONE_TO_SUB = {"NOR": "N", "NE": "NE", "SECO": "SE", "SUL": "S"}
INMET_HEADER = (
    "Data;Hora UTC;PRECIPITAÇÃO TOTAL, HORÁRIO (mm);PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB);"
    "PRESSÃO ATMOSFERICA MAX.NA HORA ANT. (AUT) (mB);PRESSÃO ATMOSFERICA MIN. NA HORA ANT. (AUT) (mB);"
    "RADIACAO GLOBAL (Kj/m²);TEMPERATURA DO AR - BULBO SECO, HORARIA (°C);TEMPERATURA DO PONTO DE ORVALHO (°C);"
    "TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C);TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C);"
    "TEMPERATURA ORVALHO MAX. NA HORA ANT. (AUT) (°C);TEMPERATURA ORVALHO MIN. NA HORA ANT. (AUT) (°C);"
    "UMIDADE REL. MAX. NA HORA ANT. (AUT) (%);UMIDADE REL. MIN. NA HORA ANT. (AUT) (%);"
    "UMIDADE RELATIVA DO AR, HORARIA (%);VENTO, DIREÇÃO HORARIA (gr) (° (gr));VENTO, RAJADA MAXIMA (m/s);"
    "VENTO, VELOCIDADE HORARIA (m/s);"
)


def _ar1(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(0, sigma, n)
    out = np.empty(n)
    out[0] = eps[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _station_weather(st: pd.Series, idx_utc: pd.DatetimeIndex, zone_anom: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    lat, alt = abs(float(st["latitude"])), float(st["altitude"])
    local = idx_utc - pd.Timedelta(hours=3)
    doy = local.dayofyear.to_numpy()
    hour = local.hour.to_numpy()
    base = 27.0 - 0.28 * max(0.0, lat - 5.0) - 0.0065 * alt
    seas_amp = 0.4 + 0.17 * lat
    diurnal_amp = 3.5 + 0.05 * lat
    seasonal = seas_amp * np.cos(2 * np.pi * (doy - 20) / 365.25)
    diurnal = diurnal_amp * np.cos(2 * np.pi * (hour - 15) / 24)
    noise = _ar1(len(idx_utc), 0.9, 0.35, rng)
    temp = base + seasonal + diurnal + zone_anom + noise
    rh = np.clip(70 - 2.2 * (temp - base) + _ar1(len(idx_utc), 0.95, 2.0, rng), 12, 100)
    wind = np.clip(2.0 + 1.2 * np.cos(2 * np.pi * (hour - 14) / 24) + rng.gamma(1.5, 0.6, len(idx_utc)), 0, None)
    pressure = 1013.0 - alt * 0.115 + _ar1(len(idx_utc), 0.98, 0.3, rng)
    precip = np.where(rng.random(len(idx_utc)) < 0.04 + 0.03 * (seasonal > 0), rng.gamma(0.8, 3.0, len(idx_utc)), 0.0)
    return pd.DataFrame(
        {
            "temp": temp,
            "temp_max": temp + np.abs(rng.normal(0.4, 0.2, len(idx_utc))),
            "temp_min": temp - np.abs(rng.normal(0.4, 0.2, len(idx_utc))),
            "rh": rh,
            "wind": wind,
            "pressure": pressure,
            "precip": precip,
        },
        index=idx_utc,
    )


def _inject_weather_defects(df: pd.DataFrame, rng: np.random.Generator, long_gap: bool) -> pd.DataFrame:
    n = len(df)
    df = df.copy()
    for _ in range(rng.integers(3, 9)):  # short sensor gaps (-9999)
        start, length = rng.integers(0, n - 4), rng.integers(1, 4)
        df.iloc[start : start + length, :] = np.nan
    if long_gap:  # multi-day outage that must NOT be interpolated
        start = rng.integers(0, n - 200)
        df.iloc[start : start + int(rng.integers(48, 150)), :] = np.nan
    spike = rng.integers(0, n)
    df.iloc[spike, df.columns.get_loc("temp")] = 61.3  # out-of-range sensor error
    return df


def _write_station_csv(st: pd.Series, df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    region_geo = {"NOR": "N", "NE": "NE", "CO": "CO", "SE": "SE", "SUL": "S"}[st["region"]]
    buf.write(f"REGIAO:;{region_geo}\nUF:;{st['state']}\nESTACAO:;{st['station_name']}\n")
    buf.write(f"CODIGO (WMO):;{st['station_id']}\nLATITUDE:;{str(st['latitude']).replace('.', ',')}\n")
    buf.write(f"LONGITUDE:;{str(st['longitude']).replace('.', ',')}\nALTITUDE:;{str(st['altitude']).replace('.', ',')}\n")
    buf.write("DATA DE FUNDACAO:;01/01/00\n")
    buf.write(INMET_HEADER + "\n")

    def col(x: pd.Series) -> pd.Series:
        return x.map(lambda v: "-9999" if np.isnan(v) else f"{v:.1f}".replace(".", ","))

    ts = df.index.to_series()
    lines = (
        ts.dt.strftime("%Y/%m/%d")
        + ";"
        + ts.dt.strftime("%H%M")
        + " UTC;"
        + col(df["precip"])
        + ";"
        + col(df["pressure"])
        + ";-9999;-9999;-9999;"
        + col(df["temp"])
        + ";-9999;"
        + col(df["temp_max"])
        + ";"
        + col(df["temp_min"])
        + ";-9999;-9999;-9999;-9999;"
        + col(df["rh"])
        + ";-9999;-9999;"
        + col(df["wind"])
        + ";"
    ).tolist()
    dup_rows = np.random.default_rng(zlib.crc32(st["station_id"].encode())).integers(0, len(lines), 2)
    for i in sorted(dup_rows, reverse=True):
        lines.insert(int(i) + 1, lines[int(i)])  # duplicated timestamp
    buf.write("\n".join(lines) + "\n")
    return buf.getvalue().encode("latin-1")


def generate_synthetic_raw(raw_dir: Path, stations: pd.DataFrame, years: list[int], seed: int = 42) -> dict[str, list[Path]]:
    """Write synthetic ONS CSVs, INMET yearly ZIPs and a BCB JSON under ``raw_dir``."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{min(years)}-01-01 00:00")
    end = pd.Timestamp(f"{max(years)}-12-31 23:00")
    idx_utc = pd.date_range(start, end + pd.Timedelta(hours=3), freq="h")  # covers local year end
    n = len(idx_utc)
    zone_anom = {z: _ar1(n, 0.995, 0.12, rng) for z in ZONE_TO_SUB}
    weather: dict[str, pd.DataFrame] = {}
    for _, st in stations.iterrows():
        weather[st["station_id"]] = _station_weather(st, idx_utc, zone_anom[st["load_zone"]], rng)

    # --- zone temperature (local time) used to build load ------------------
    local_idx = idx_utc - pd.Timedelta(hours=3)
    zone_temp = {}
    for zone in ZONE_TO_SUB:
        st_z = stations[(stations["load_zone"] == zone) & (stations["weight"] > 0)]
        w = st_z["weight"].to_numpy()
        temps = np.column_stack([weather[s]["temp"].to_numpy() for s in st_z["station_id"]])
        zone_temp[zone] = pd.Series(temps @ w / w.sum(), index=local_idx)

    # --- ONS load -----------------------------------------------------------
    br_hol = holidays.Brazil(years=range(min(years), max(years) + 1))
    ons_paths = []
    load_frames = []
    for zone, sub in ZONE_TO_SUB.items():
        name, base, beta, _ = SUBSYSTEMS[sub]
        t = zone_temp[zone].loc[start:end]
        idx = t.index
        hour = idx.hour.to_numpy()
        dow = idx.dayofweek.to_numpy()
        years_frac = (idx - start).total_seconds().to_numpy() / (365.25 * 86400)
        daily = 1 + 0.10 * np.cos(2 * np.pi * (hour - 15) / 24) + 0.05 * np.cos(2 * np.pi * (hour - 20) / 12) - 0.05 * (hour < 6)
        week = np.select([dow == 5, dow == 6], [0.93, 0.86], 1.0)
        hol = np.array([d in br_hol for d in idx.date])
        week = np.where(hol, 0.85, week)
        cdd = np.clip(t.to_numpy() - 22.0, 0, None)
        load = base * (1 + 0.02 * years_frac) * daily * week + beta * cdd + 0.02 * beta * cdd**2
        load *= 1 + _ar1(len(idx), 0.97, 0.004, rng)
        load_frames.append(pd.DataFrame({"id_subsistema": sub, "nom_subsistema": name, "din_instante": idx, "val": load}))
    ons_all = pd.concat(load_frames, ignore_index=True)
    # defects: missing hours, a 6h gap, duplicates, spike, negative value
    drop = rng.choice(len(ons_all), 12, replace=False)
    gap_start = ons_all.index[
        (ons_all["id_subsistema"] == "NE") & (ons_all["din_instante"] == pd.Timestamp(f"{years[min(1, len(years) - 1)]}-03-10 02:00"))
    ]
    drop = np.concatenate([drop, np.arange(gap_start[0], gap_start[0] + 6)]) if len(gap_start) else drop
    ons_all = ons_all.drop(index=drop)
    ons_all = pd.concat([ons_all, ons_all.sample(5, random_state=seed)], ignore_index=True)
    spike_i = ons_all.sample(1, random_state=seed + 1).index[0]
    ons_all.loc[spike_i, "val"] *= 1.8
    neg_i = ons_all.sample(1, random_state=seed + 2).index[0]
    ons_all.loc[neg_i, "val"] = -50.0
    (raw_dir / "ons").mkdir(parents=True, exist_ok=True)
    for year in years:
        part = ons_all[ons_all["din_instante"].dt.year == year].sort_values(["id_subsistema", "din_instante"])
        out = part.assign(
            din_instante=part["din_instante"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            val_cargaenergiahomwmed=part["val"].round(4),
        )[["id_subsistema", "nom_subsistema", "din_instante", "val_cargaenergiahomwmed"]]
        p = raw_dir / "ons" / f"CURVA_CARGA_{year}.csv"
        out.to_csv(p, sep=";", index=False)
        ons_paths.append(p)

    # --- INMET yearly ZIPs ---------------------------------------------------
    (raw_dir / "inmet").mkdir(parents=True, exist_ok=True)
    inmet_paths = []
    long_gap_stations = set(stations["station_id"].sample(min(6, max(1, len(stations) // 3)), random_state=seed))
    for year in years:
        zpath = raw_dir / "inmet" / f"{year}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for _, st in stations.iterrows():
                sid = st["station_id"]
                if sid == "A203" and len(years) > 1 and year == years[1]:
                    continue  # missing station-year
                w = weather[sid]
                w_year = w[w.index.year == year]
                w_year = _inject_weather_defects(w_year, rng, sid in long_gap_stations)
                fname = f"{year}/INMET_{st['region']}_{st['state']}_{sid}_{st['station_name']}_01-01-{year}_A_31-12-{year}.CSV"
                zf.writestr(fname, _write_station_csv(st, w_year))
        inmet_paths.append(zpath)

    # --- BCB IBC-Br -----------------------------------------------------------
    months = pd.date_range(f"{min(years) - 1}-01-01", f"{max(years)}-12-01", freq="MS")
    ibc = 140 * (1 + 0.022) ** (np.arange(len(months)) / 12) + _ar1(len(months), 0.6, 0.6, rng)
    payload = [{"data": m.strftime("%d/%m/%Y"), "valor": f"{v:.2f}"} for m, v in zip(months, ibc, strict=True)]
    bcb_path = raw_dir / "bcb" / "sgs_24364.json"
    bcb_path.parent.mkdir(parents=True, exist_ok=True)
    bcb_path.write_text(json.dumps(payload), encoding="utf-8")
    (raw_dir / "SYNTHETIC_DATA_README.txt").write_text(
        "All files in this directory are SYNTHETIC, generated by src/data/synthetic.py "
        "in the official ONS/INMET/BCB formats. They are not real measurements.\n",
        encoding="utf-8",
    )
    log.info("synthetic raw data written to %s (%d ONS files, %d INMET zips)", raw_dir, len(ons_paths), len(inmet_paths))
    return {"ons": ons_paths, "inmet": inmet_paths, "bcb": [bcb_path]}
