"""Market-data storage: Parquet dataset primary, SQLite fallback (Spec §8.4)."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from system1.core.settings import load_settings
from system1.persistence.database import Database
from system1.persistence.repositories.candle_repository import CandleRepository

REPO_ROOT = Path(__file__).resolve().parents[3]


def _safe(value: str) -> str:
    return value.replace("/", "_").replace(":", "_").replace(" ", "")


class CandleStore(Protocol):
    def upsert(self, rows: list[dict]) -> int: ...
    def read(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: int | None = None,
        end: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]: ...
    def count(self, *, exchange: str, symbol: str, timeframe: str) -> int: ...
    def latest_timestamp(self, *, exchange: str, symbol: str, timeframe: str) -> int | None: ...


class SqliteCandleStore:
    def __init__(self, database: Database) -> None:
        self.database = database

    def upsert(self, rows: list[dict]) -> int:
        with self.database.session() as session:
            return CandleRepository(session).upsert_many(rows)

    def read(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: int | None = None,
        end: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        with self.database.session() as session:
            candles = CandleRepository(session).range(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                limit=limit,
            )
            return [
                [
                    float(c.timestamp),
                    float(c.open),
                    float(c.high),
                    float(c.low),
                    float(c.close),
                    float(c.volume),
                ]
                for c in candles
            ]

    def count(self, *, exchange: str, symbol: str, timeframe: str) -> int:
        with self.database.session() as session:
            return CandleRepository(session).count(
                exchange=exchange, symbol=symbol, timeframe=timeframe
            )

    def latest_timestamp(self, *, exchange: str, symbol: str, timeframe: str) -> int | None:
        with self.database.session() as session:
            return CandleRepository(session).latest_timestamp(
                exchange=exchange, symbol=symbol, timeframe=timeframe
            )


class ParquetCandleStore:
    """One Parquet file per exchange/symbol/timeframe, deduplicated on timestamp."""

    COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

    def __init__(self, root: Path | str | None = None) -> None:
        settings = load_settings()
        self.root = Path(root or settings.market_data.directory)
        if not self.root.is_absolute():
            self.root = REPO_ROOT / self.root

    def _path(self, exchange: str, symbol: str, timeframe: str) -> Path:
        return self.root / _safe(exchange) / _safe(symbol) / f"{_safe(timeframe)}.parquet"

    @staticmethod
    def _frame(rows: list[list[float]]):  # type: ignore[no-untyped-def]
        import pandas as pd

        return pd.DataFrame(rows, columns=ParquetCandleStore.COLUMNS)

    def _load(self, path: Path):
        import pandas as pd

        if not path.is_file():
            return pd.DataFrame(columns=self.COLUMNS)
        return pd.read_parquet(path)

    def upsert(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        frame = self._frame(
            [
                [
                    int(r["timestamp"]),
                    float(r["open"]),
                    float(r["high"]),
                    float(r["low"]),
                    float(r["close"]),
                    float(r["volume"]),
                ]
                for r in rows
            ]
        )
        key = rows[0]
        path = self._path(key["exchange"], key["symbol"], key["timeframe"])
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = self._load(path)
        before = len(existing)
        combined = (
            frame
            if existing.empty
            else __import__("pandas").concat([existing, frame], ignore_index=True)
        )
        combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        combined.to_parquet(path, index=False)
        return max(0, len(combined) - before)

    def read(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: int | None = None,
        end: int | None = None,
        limit: int | None = None,
    ) -> list[list[float]]:
        frame = self._load(self._path(exchange, symbol, timeframe))
        if frame.empty:
            return []
        if start is not None:
            frame = frame[frame["timestamp"] >= start]
        if end is not None:
            frame = frame[frame["timestamp"] <= end]
        # ``limit`` without an explicit start means "latest N bars".
        if limit is not None and start is None:
            frame = frame.sort_values("timestamp", ascending=False).head(limit)
        else:
            frame = frame.sort_values("timestamp")
            if limit is not None:
                frame = frame.head(limit)
        frame = frame.sort_values("timestamp")
        return frame.astype(float).values.tolist()

    def count(self, *, exchange: str, symbol: str, timeframe: str) -> int:
        return int(len(self._load(self._path(exchange, symbol, timeframe))))

    def latest_timestamp(self, *, exchange: str, symbol: str, timeframe: str) -> int | None:
        frame = self._load(self._path(exchange, symbol, timeframe))
        if frame.empty:
            return None
        return int(frame["timestamp"].max())


def build_store(database: Database, storage: str | None = None) -> CandleStore:
    settings = load_settings()
    choice = (storage or settings.market_data.storage).lower()
    if choice == "parquet":
        try:
            import pandas  # noqa: F401
            import pyarrow  # noqa: F401

            return ParquetCandleStore()
        except ImportError:
            return SqliteCandleStore(database)
    return SqliteCandleStore(database)
