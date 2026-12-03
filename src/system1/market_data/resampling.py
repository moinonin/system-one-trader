"""OHLCV resampling with UTC alignment and incomplete-bucket exclusion (Spec §8.2)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Sequence

from system1.market_data.timeframes import (
    align_timestamp,
    bucket_end,
    derive_source,
    get_timeframe,
)

Row = Sequence[float]


def _as_row(row: Row | dict) -> list[float]:
    if isinstance(row, dict):
        return [
            float(row["timestamp"]),
            float(row["open"]),
            float(row["high"]),
            float(row["low"]),
            float(row["close"]),
            float(row["volume"]),
        ]
    return [float(v) for v in row]


def resample_ohlcv(
    rows: Iterable[Row | dict],
    target_timeframe: str,
    *,
    now_ms: int | None = None,
    drop_incomplete: bool = True,
) -> list[list[float]]:
    """Aggregate lower-timeframe OHLCV rows into ``target_timeframe`` buckets.

    Open = first open, High = max high, Low = min low, Close = last close,
    Volume = sum. Buckets whose end is after ``now_ms`` are excluded when
    ``drop_incomplete`` is true.
    """
    spec = get_timeframe(target_timeframe)
    source = derive_source(target_timeframe)
    ordered = sorted((_as_row(r) for r in rows), key=lambda r: r[0])

    buckets: dict[int, list[list[float]]] = {}
    for row in ordered:
        if source:
            # A derived timeframe can only be built from rows on its source grid.
            if not _is_source_row(row, source):
                continue
        key = align_timestamp(int(row[0]), target_timeframe)
        buckets.setdefault(key, []).append(row)

    out: list[list[float]] = []
    for open_ts in sorted(buckets):
        end = bucket_end(open_ts, target_timeframe)
        if now_ms is not None and drop_incomplete and end > now_ms:
            continue
        group = buckets[open_ts]
        out.append(
            [
                float(open_ts),
                group[0][1],
                max(r[2] for r in group),
                min(r[3] for r in group),
                group[-1][4],
                sum(r[5] for r in group),
            ]
        )
    return out


def _is_source_row(row: list[float], source: str) -> bool:
    spec = get_timeframe(source)
    if spec.kind == "months":
        ts = int(row[0])
        dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
        return ts == align_timestamp(ts, source) and dt.day == 1
    expected = spec.minutes * 60_000 if spec.minutes else None
    if expected is None:
        return False
    return int(row[0]) % expected == 0


def resample_monthly(rows: Iterable[Row | dict]) -> list[list[float]]:
    """Convenience wrapper for calendar-month aggregation of daily candles."""
    return resample_ohlcv(rows, "1M", now_ms=None, drop_incomplete=False)
