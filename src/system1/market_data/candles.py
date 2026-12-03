"""Unified candle query API over storage (Spec §8.4)."""
from __future__ import annotations

from dataclasses import dataclass

from system1.market_data.resampling import resample_ohlcv
from system1.market_data.storage import CandleStore
from system1.market_data.timeframes import derive_source, get_timeframe
from system1.market_data.validation import detect_gaps, validate_ohlcv


@dataclass
class CandleInspection:
    exchange: str
    symbol: str
    timeframe: str
    count: int
    first_timestamp: int | None
    last_timestamp: int | None
    gaps: int
    valid: bool
    errors: list[str]

    def as_dict(self) -> dict:
        return {
            "exchange": self.exchange,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "count": self.count,
            "first_timestamp": self.first_timestamp,
            "last_timestamp": self.last_timestamp,
            "gaps": self.gaps,
            "valid": self.valid,
            "errors": self.errors,
        }


class CandleService:
    def __init__(self, store: CandleStore) -> None:
        self.store = store

    def query(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: int | None = None,
        end: int | None = None,
        limit: int | None = None,
        allow_derive: bool = True,
    ) -> list[list[float]]:
        rows = self.store.read(
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            limit=limit,
        )
        if rows or not allow_derive:
            return rows
        source = derive_source(timeframe)
        if source is None:
            return []
        base = self.store.read(
            exchange=exchange, symbol=symbol, timeframe=source, start=start, end=end
        )
        if not base:
            return []
        derived = resample_ohlcv(base, timeframe)
        return derived[:limit] if limit else derived

    def inspect(self, *, exchange: str, symbol: str, timeframe: str) -> CandleInspection:
        rows = self.query(exchange=exchange, symbol=symbol, timeframe=timeframe)
        if not rows:
            return CandleInspection(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                count=0,
                first_timestamp=None,
                last_timestamp=None,
                gaps=0,
                valid=True,
                errors=[],
            )
        timestamps = [int(r[0]) for r in rows]
        gaps = detect_gaps(timestamps, timeframe)
        report = validate_ohlcv(
            rows, timeframe, allow_gaps=not get_timeframe(timeframe).native
        )
        return CandleInspection(
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            count=len(rows),
            first_timestamp=timestamps[0],
            last_timestamp=timestamps[-1],
            gaps=len(gaps),
            valid=report.valid,
            errors=report.errors,
        )

    def validate(self, *, exchange: str, symbol: str, timeframe: str, strict: bool = False):
        rows = self.query(exchange=exchange, symbol=symbol, timeframe=timeframe)
        return validate_ohlcv(rows, timeframe, allow_gaps=not strict)
