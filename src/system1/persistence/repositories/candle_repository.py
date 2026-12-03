"""Candle repository with idempotent upserts."""
from __future__ import annotations

from decimal import Decimal

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from system1.persistence.models import Candle
from system1.persistence.repositories.base import Repository


class CandleRepository(Repository[Candle]):
    model = Candle

    def upsert_many(self, rows: list[dict]) -> int:
        """Insert candles, skipping duplicates on (exchange, symbol, timeframe, timestamp)."""
        if not rows:
            return 0
        inserted = 0
        for row in rows:
            payload = {
                "exchange": row["exchange"],
                "symbol": row["symbol"],
                "timeframe": row["timeframe"],
                "timestamp": int(row["timestamp"]),
                "open": Decimal(str(row["open"])),
                "high": Decimal(str(row["high"])),
                "low": Decimal(str(row["low"])),
                "close": Decimal(str(row["close"])),
                "volume": Decimal(str(row["volume"])),
            }
            stmt = (
                sqlite_insert(Candle)
                .values(**payload)
                .on_conflict_do_nothing(
                    index_elements=["exchange", "symbol", "timeframe", "timestamp"]
                )
            )
            result = self.session.execute(stmt)
            inserted += int(result.rowcount or 0)
        self.session.flush()
        return inserted

    def range(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: int | None = None,
        end: int | None = None,
        limit: int | None = None,
    ) -> list[Candle]:
        stmt = select(Candle).where(
            Candle.exchange == exchange,
            Candle.symbol == symbol,
            Candle.timeframe == timeframe,
        )
        if start is not None:
            stmt = stmt.where(Candle.timestamp >= start)
        if end is not None:
            stmt = stmt.where(Candle.timestamp <= end)
        # ``limit`` without an explicit start means "latest N bars": sort DESC
        # before limiting, then restore chronological order for callers.
        latest_mode = limit is not None and start is None
        if latest_mode:
            stmt = stmt.order_by(Candle.timestamp.desc()).limit(limit)
            rows = list(self.session.scalars(stmt))
            rows.reverse()
            return rows
        stmt = stmt.order_by(Candle.timestamp)
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt))

    def latest_timestamp(self, *, exchange: str, symbol: str, timeframe: str) -> int | None:
        return self.session.scalar(
            select(func.max(Candle.timestamp)).where(
                Candle.exchange == exchange,
                Candle.symbol == symbol,
                Candle.timeframe == timeframe,
            )
        )

    def count(self, *, exchange: str, symbol: str, timeframe: str) -> int:
        return int(
            self.session.scalar(
                select(func.count())
                .select_from(Candle)
                .where(
                    Candle.exchange == exchange,
                    Candle.symbol == symbol,
                    Candle.timeframe == timeframe,
                )
            )
            or 0
        )

    def delete_range(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: int | None = None,
        end: int | None = None,
    ) -> int:
        stmt = delete(Candle).where(
            Candle.exchange == exchange,
            Candle.symbol == symbol,
            Candle.timeframe == timeframe,
        )
        if start is not None:
            stmt = stmt.where(Candle.timestamp >= start)
        if end is not None:
            stmt = stmt.where(Candle.timestamp <= end)
        result = self.session.execute(stmt)
        return int(result.rowcount or 0)
