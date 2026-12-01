"""Ingestion parsers (ONS, INMET, BCB) and the synthetic generator — offline."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

from src.data import bcb, inmet, ons
from src.data.synthetic import generate_synthetic_raw

INMET_CSV = (
    "REGIAO:;SE\nUF:;SP\nESTACAO:;SAO PAULO - MIRANTE\nCODIGO (WMO):;A701\nLATITUDE:;-23,49\n"
    "LONGITUDE:;-46,62\nALTITUDE:;785,64\nDATA DE FUNDACAO:;24/07/06\n"
    "Data;Hora UTC;PRECIPITAÇÃO TOTAL, HORÁRIO (mm);PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB);"
    "TEMPERATURA DO AR - BULBO SECO, HORARIA (°C);TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C);"
    "TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C);UMIDADE RELATIVA DO AR, HORARIA (%);VENTO, VELOCIDADE HORARIA (m/s);\n"
    "2024/01/01;0000 UTC;0;925,1;22,5;23,0;22,0;80;1,2;\n"
    "2024/01/01;0100 UTC;0;925,0;-9999;-9999;-9999;-9999;-9999;\n"
    "2024/01/01;0200 UTC;0,2;924,8;21,9;22,4;21,5;83;0,9;\n"
)


def test_parse_ons_file_with_ids_and_names(tmp_path):
    p = tmp_path / "CURVA_CARGA_2024.csv"
    p.write_text(
        "id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed\n"
        "SE;SUDESTE;2024-01-01 00:00:00;40000.5\nN;NORTE;2024-01-01 00:00:00;7000\nS;SUL;bad-date;1\n"
    )
    df = ons.parse_ons_file(p)
    assert set(df["subsystem"]) == {"SE", "N"}
    assert df.loc[df["subsystem"] == "SE", "load_mw"].iloc[0] == 40000.5
    p2 = tmp_path / "CURVA_CARGA_2023.csv"
    p2.write_text("nom_subsistema;din_instante;val_cargaenergiahomwmed\nNORDESTE;2023-01-01 00:00:00;12000\n")
    assert ons.parse_ons_file(p2)["subsystem"].iloc[0] == "NE"


def test_parse_inmet_station_handles_header_sentinel_and_decimal_comma():
    df, meta = inmet.parse_station_csv(INMET_CSV.encode("latin-1"))
    assert meta["CODIGO (WMO)"] == "A701"
    assert len(df) == 3
    assert df["temp"].iloc[0] == 22.5
    assert np.isnan(df["temp"].iloc[1])  # -9999 -> NaN (bug B5 of the original notebook)
    assert df["pressure"].iloc[2] == 924.8
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2024-01-01 00:00")


def test_extract_station_from_zip_and_utc_to_local(tmp_path):
    z = tmp_path / "2024.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("2024/INMET_SE_SP_A701_SAO PAULO - MIRANTE_01-01-2024_A_31-12-2024.CSV", INMET_CSV.encode("latin-1"))
    assert inmet.extract_station_year(z, "A999") is None
    stations = pd.DataFrame({"station_id": ["A701"]})
    (tmp_path / "inmet").mkdir()
    z.rename(tmp_path / "inmet" / "2024.zip")
    data, avail = inmet.load_stations(stations, [2024], tmp_path)
    assert avail["found"].all()
    assert data["timestamp"].iloc[0] == pd.Timestamp("2023-12-31 21:00")  # UTC-3


def test_parse_ibcbr(tmp_path):
    p = tmp_path / "sgs.json"
    p.write_text(json.dumps([{"data": "01/01/2024", "valor": "140.1"}, {"data": "01/02/2024", "valor": "141.0"}]))
    df = bcb.parse_ibcbr(p)
    assert list(df["ibc_br"]) == [140.1, 141.0]
    assert df["month"].iloc[1] == pd.Timestamp("2024-02-01")


def test_synthetic_generator_writes_official_formats(tmp_path, settings):
    st = settings.stations[settings.stations["station_id"].isin(["A101", "A401", "A701", "A801", "A001"])]
    paths = generate_synthetic_raw(tmp_path, st, [2024], seed=1)
    load = ons.load_ons([2024], tmp_path)
    assert set(load["subsystem"]) == {"N", "NE", "SE", "S"}
    assert (load["load_mw"] < 0).sum() == 1  # injected invalid value
    data, avail = inmet.load_stations(st, [2024], tmp_path)
    assert avail["found"].all() and data["temp"].isna().any()
    assert bcb.parse_ibcbr(paths["bcb"][0])["ibc_br"].notna().all()
