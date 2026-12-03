"""Paginated historical OHLCV downloader (Spec §8.3)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from system1.market_data.timeframes import timeframe_to_ms
from system1.market_data.validation import detect_gaps, validate_ohlcv


class OHLCVSource(Protocol):
    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]: ...


def parse_timestamp(value: str | int | None, *, end: bool = False) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = value.strip()
    if text.isdigit():
        return int(text)
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            ts = int(dt.timestamp() * 1000)
            if fmt == "%Y-%m-%d" and end:
                ts += 86_400_000 - 1
            return ts
        except ValueError:
            continue
    raise ValueError(f"unsupported timestamp {value!r}; use YYYY-MM-DD or epoch ms")


@dataclass
class DownloadMetadata:
    exchange: str
    symbol: str
    timeframe: str
    start_ms: int | None
    end_ms: int | None
    rows: int = 0
    inserted: int = 0
    pages: int = 0
    gaps: int = 0
    validation_errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "exchange": self.exchange,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "rows": self.rows,
            "inserted": self.inserted,
            "pages": self.pages,
            "gaps": self.gaps,
            "validation_errors": self.validation_errors,
        }


class HistoricalDownloader:
    def __init__(self, source: OHLCVSource, *, page_limit: int = 1000, sleep_s: float = 0.0) -> None:
        self.source = source
        self.page_limit = page_limit
        self.sleep_s = sleep_s

    async def download(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start_ms: int | None = None,
        end_ms: int | None = None,
        max_pages: int = 10_000,
    ) -> tuple[list[list[float]], DownloadMetadata]:
        step = timeframe_to_ms(timeframe)
        cursor = start_ms
        collected: list[list[float]] = []
        pages = 0
        while pages < max_pages:
            batch = await self.source.get_ohlcv(
                symbol, timeframe, since=cursor, limit=self.page_limit
            )
            if not batch:
                break
            pages += 1
            rows = sorted(([float(v) for v in row[:6]] for row in batch), key=lambda r: r[0])
            for row in rows:
                if end_ms is not None and int(row[0]) > end_ms:
                    continue
                collected.append(row)
            last_ts = int(rows[-1][0])
            if end_ms is not None and last_ts >= end_ms:
                break
            if cursor is not None and last_ts < cursor:
                break
            next_cursor = last_ts + step
            if cursor is not None and next_cursor <= cursor:
                break
            cursor = next_cursor
            if self.sleep_s:
                await asyncio.sleep(self.sleep_s)
            if len(batch) < self.page_limit:
                break

        # Deduplicate on timestamp, preserving ordering.
        deduped: dict[int, list[float]] = {}
        for row in collected:
            deduped[int(row[0])] = row
        rows = [deduped[key] for key in sorted(deduped)]
        gaps = detect_gaps([int(r[0]) for r in rows], timeframe) if rows else []
        report = validate_ohlcv(rows, timeframe, allow_gaps=True) if rows else None
        metadata = DownloadMetadata(
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start_ms=start_ms,
            end_ms=end_ms,
            rows=len(rows),
            pages=pages,
            gaps=len(gaps),
            validation_errors=list(report.errors) if report else [],
        )
        return rows, metadata


async def download_and_store(
    downloader: HistoricalDownloader,
    store: Any,
    *,
    exchange: str,
    symbol: str,
    timeframe: str,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> DownloadMetadata:
    rows, meta = await downloader.download(
        exchange=exchange,
        symbol=symbol,
        timeframe=timeframe,
        start_ms=start_ms,
        end_ms=end_ms,
    )
    payload = [
        {
            "exchange": exchange,
            "symbol": symbol,
            "timeframe": timeframe,
            "timestamp": int(row[0]),
            "open": row[1],
            "high": row[2],
            "low": row[3],
            "close": row[4],
            "volume": row[5],
        }
        for row in rows
    ]
    meta.inserted = store.upsert(payload)
    return meta
