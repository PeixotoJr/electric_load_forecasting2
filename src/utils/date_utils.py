"""Time-zone and hourly-index helpers.

Convention used across the project: timestamps are **tz-naive Brasilia local
time** (America/Sao_Paulo), the convention of ONS `din_instante`. INMET data
(published in UTC) are converted to this convention on ingestion. Brazil has
not observed daylight saving time since 2019, so the offset is a constant
UTC-03:00 for 2019 onward; :func:`assert_fixed_offset` enforces that
assumption instead of silently relying on it.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

LOCAL_TZ = "America/Sao_Paulo"


def assert_fixed_offset(start: pd.Timestamp, end: pd.Timestamp, tz: str = LOCAL_TZ) -> None:
    """Raise if the UTC offset of ``tz`` changes between ``start`` and ``end`` (DST)."""
    rng = pd.date_range(pd.Timestamp(start).floor("D"), pd.Timestamp(end).ceil("D"), freq="D")
    offsets = {ts.tz_localize(ZoneInfo(tz)).utcoffset() for ts in rng}
    if len(offsets) > 1:
        raise ValueError(
            f"Time zone {tz} has DST transitions between {start} and {end}; "
            "naive local timestamps would be ambiguous. Use tz-aware handling for this period."
        )


def utc_to_local_naive(ts: pd.Series | pd.DatetimeIndex, tz: str = LOCAL_TZ) -> pd.Series | pd.DatetimeIndex:
    """Convert UTC timestamps (naive or aware) to tz-naive local time."""
    if isinstance(ts, pd.Series):
        s = pd.to_datetime(ts)
        if s.dt.tz is None:
            s = s.dt.tz_localize("UTC")
        return s.dt.tz_convert(tz).dt.tz_localize(None)
    idx = pd.DatetimeIndex(ts)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(tz).tz_localize(None)


def hourly_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Complete hourly index between ``start`` and ``end`` inclusive."""
    return pd.date_range(pd.Timestamp(start).floor("h"), pd.Timestamp(end).floor("h"), freq="h", name="timestamp")


def future_index(origin: pd.Timestamp, horizon_hours: int) -> pd.DatetimeIndex:
    """Hourly timestamps ``origin, origin+1h, ..., origin+(horizon-1)h``.

    ``origin`` is the first hour being forecast; all information strictly before it is history.
    """
    return pd.date_range(pd.Timestamp(origin), periods=horizon_hours, freq="h", name="timestamp")
