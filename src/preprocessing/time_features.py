"""Calendar, holiday and cyclical features (all known in advance)."""

from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd


@lru_cache(maxsize=64)
def _holiday_dates(years: tuple[int, ...], subdiv: str | None) -> frozenset:
    if subdiv is None:
        cal = holidays.Brazil(years=years)
    else:
        cal = holidays.Brazil(subdiv=subdiv, years=years)
    return frozenset(cal.keys())


def holiday_flags(index: pd.DatetimeIndex, states: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (national_holiday, regional_holiday) 0/1 arrays.

    The regional flag is 1 when the date is a holiday in *any* of ``states``
    (state holidays + national holidays).
    """
    years = tuple(sorted(set(index.year)))
    dates = index.normalize().date
    national = _holiday_dates(years, None)
    nat = np.fromiter((d in national for d in dates), dtype=int, count=len(dates))
    if not states:
        return nat, nat.copy()
    regional: set = set()
    for st in states:
        regional |= _holiday_dates(years, st)
    reg = np.fromiter((d in regional for d in dates), dtype=int, count=len(dates))
    return nat, np.maximum(nat, reg)


def holiday_table(years: list[int], states: list[str] | None = None) -> pd.DataFrame:
    """Holiday table in Prophet format (``ds``, ``holiday``)."""
    rows = []
    cal = holidays.Brazil(years=years)
    rows += [{"ds": pd.Timestamp(d), "holiday": "national"} for d in cal]
    for st in states or []:
        state_only = set(holidays.Brazil(subdiv=st, years=years)) - set(cal)
        rows += [{"ds": pd.Timestamp(d), "holiday": f"state_{st}"} for d in state_only]
    return pd.DataFrame(rows).drop_duplicates().sort_values("ds").reset_index(drop=True)


def southern_season(month: np.ndarray) -> np.ndarray:
    return np.select(
        [np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])],
        ["verao", "outono", "inverno"],
        "primavera",
    )


def calendar_features(index: pd.DatetimeIndex, holiday_states: list[str] | None = None, fourier_week_order: int = 3) -> pd.DataFrame:
    """Deterministic calendar features for ``index`` (past or future)."""
    idx = pd.DatetimeIndex(index)
    hour, dow, month = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.month.to_numpy()
    nat, reg = holiday_flags(idx, holiday_states)
    df = pd.DataFrame(index=idx)
    df["hour"] = hour
    df["day"] = idx.day.to_numpy()
    df["dow"] = dow
    df["month"] = month
    df["year"] = idx.year.to_numpy()
    df["doy"] = idx.dayofyear.to_numpy()
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_saturday"] = (dow == 5).astype(int)
    df["is_sunday"] = (dow == 6).astype(int)
    df["is_holiday"] = nat
    df["is_holiday_regional"] = reg
    df["is_working_day"] = ((dow < 5) & (reg == 0)).astype(int)
    df["season"] = southern_season(month)
    df["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    df["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    df["sin_month"] = np.sin(2 * np.pi * month / 12)
    df["cos_month"] = np.cos(2 * np.pi * month / 12)
    df["sin_doy"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    how = dow * 24 + hour  # hour of week
    for k in range(1, fourier_week_order + 1):
        df[f"fw_sin_{k}"] = np.sin(2 * np.pi * k * how / 168)
        df[f"fw_cos_{k}"] = np.cos(2 * np.pi * k * how / 168)
    return df
