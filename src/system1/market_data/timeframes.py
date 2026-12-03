"""Canonical timeframe registry (Spec §8.1, §8.2)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

MINUTE_MS = 60_000
HOUR_MS = 60 * MINUTE_MS
DAY_MS = 24 * HOUR_MS


class UnsupportedTimeframe(ValueError):
    pass


@dataclass(frozen=True)
class TimeframeSpec:
    name: str
    minutes: int | None
    native: bool
    kind: str  # minutes | hours | days | weeks | months
    source: str | None = None

    def to_ms(self) -> int | None:
        return None if self.minutes is None else self.minutes * MINUTE_MS


TIMEFRAMES: dict[str, TimeframeSpec] = {
    # Minutes (Bybit native)
    "1m": TimeframeSpec("1m", 1, True, "minutes"),
    "3m": TimeframeSpec("3m", 3, True, "minutes"),
    "5m": TimeframeSpec("5m", 5, True, "minutes"),
    "15m": TimeframeSpec("15m", 15, True, "minutes"),
    "30m": TimeframeSpec("30m", 30, True, "minutes"),
    # Hours
    "1h": TimeframeSpec("1h", 60, True, "hours"),
    "2h": TimeframeSpec("2h", 120, True, "hours"),
    "4h": TimeframeSpec("4h", 240, True, "hours"),
    "6h": TimeframeSpec("6h", 360, True, "hours"),
    "8h": TimeframeSpec("8h", 480, False, "hours", source="4h"),
    "12h": TimeframeSpec("12h", 720, True, "hours"),
    # Days
    "1d": TimeframeSpec("1d", 1440, True, "days"),
    "3d": TimeframeSpec("3d", 4320, False, "days", source="1d"),
    # Weeks / months
    "1w": TimeframeSpec("1w", 10080, True, "weeks"),
    "1M": TimeframeSpec("1M", None, True, "months"),  # calendar month, NOT 1 minute
}

SORTED_TIMEFRAMES = sorted(
    TIMEFRAMES.values(), key=lambda s: (s.minutes is None, s.minutes or 0)
)


def get_timeframe(name: str) -> TimeframeSpec:
    try:
        return TIMEFRAMES[name]
    except KeyError as exc:
        supported = ", ".join(TIMEFRAMES)
        raise UnsupportedTimeframe(
            f"unsupported timeframe {name!r}; supported: {supported}"
        ) from exc


def timeframe_to_ms(name: str) -> int:
    spec = get_timeframe(name)
    if spec.minutes is None:
        raise UnsupportedTimeframe("1M has no fixed duration; use calendar alignment")
    return spec.minutes * MINUTE_MS


def parse_timeframe(name: str) -> TimeframeSpec:
    """Accept aliases such as ``M1``/``60`` and return the canonical spec."""
    normalized = name.strip()
    aliases = {
        "m1": "1m",
        "1min": "1m",
        "60": "1h",
        "hour": "1h",
        "day": "1d",
        "week": "1w",
        "month": "1M",
    }
    normalized = aliases.get(normalized.lower(), normalized)
    if normalized.endswith("M") and normalized[:-1].isdigit():
        normalized = f"{int(normalized[:-1])}M"
    return get_timeframe(normalized)


def align_timestamp(timestamp_ms: int, timeframe: str) -> int:
    """Align an epoch-ms timestamp to the start of its timeframe bucket (UTC)."""
    spec = get_timeframe(timeframe)
    if spec.kind == "months":
        dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
        start = datetime(dt.year, dt.month, 1, tzinfo=timezone.utc)
        return int(start.timestamp() * 1000)
    if spec.kind in {"days", "weeks"} and spec.minutes and spec.minutes % 1440 == 0:
        days = spec.minutes // 1440
        if spec.kind == "weeks":
            # ISO weeks start Monday (1970-01-01 was a Thursday).
            offset = (3 * DAY_MS) % (7 * DAY_MS)
            return ((timestamp_ms - offset) // (7 * DAY_MS)) * (7 * DAY_MS) + offset
        return (timestamp_ms // (days * DAY_MS)) * (days * DAY_MS)
    step = timeframe_to_ms(timeframe)
    return (timestamp_ms // step) * step


def next_calendar_month_start(timestamp_ms: int) -> int:
    dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp() * 1000)


def bucket_end(timestamp_ms: int, timeframe: str) -> int:
    spec = get_timeframe(timeframe)
    if spec.kind == "months":
        return next_calendar_month_start(timestamp_ms)
    return timestamp_ms + timeframe_to_ms(timeframe)


def is_aligned(timestamp_ms: int, timeframe: str) -> bool:
    return align_timestamp(timestamp_ms, timeframe) == timestamp_ms


def derive_source(timeframe: str) -> str | None:
    return get_timeframe(timeframe).source


def is_native(timeframe: str) -> bool:
    return get_timeframe(timeframe).native


def timeframe_minutes(timeframe: str) -> float:
    spec = get_timeframe(timeframe)
    return float(spec.minutes or 30 * 1440)


def start_of_day_ms(timestamp_ms: int) -> int:
    return int(
        datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .timestamp()
        * 1000
    )


def add_days(timestamp_ms: int, days: int) -> int:
    dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc) + timedelta(days=days)
    return int(dt.timestamp() * 1000)
