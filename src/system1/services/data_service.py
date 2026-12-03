"""Market data service (Spec §8)."""
from __future__ import annotations

from system1.core.settings import load_settings
from system1.market_data import CandleService, HistoricalDownloader, build_store
from system1.market_data.timeframes import timeframe_to_ms
from system1.persistence.database import build_database


class DataService:
    def __init__(self) -> None:
        self.database = build_database()
        self.store = build_store(self.database)
        self.service = CandleService(self.store)

    async def download(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: str | int | None,
        end: str | int | None,
    ) -> dict:
        from system1.exchange.ccxt_client import build_ccxt_client
        from system1.market_data.downloader import download_and_store, parse_timestamp

        client = await build_ccxt_client(exchange_name=exchange, testnet=load_settings().exchange.testnet)
        await client.connect()
        try:
            downloader = HistoricalDownloader(client)
            meta = await download_and_store(
                downloader,
                self.store,
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                start_ms=parse_timestamp(start),
                end_ms=parse_timestamp(end, end=True),
            )
            return meta.as_dict()
        finally:
            await client.disconnect()

    async def update(
        self,
        *,
        exchange: str,
        symbol: str,
        timeframe: str,
    ) -> dict:
        """Fetch everything after the latest stored candle up to now."""
        latest = self.store.latest_timestamp(
            exchange=exchange, symbol=symbol, timeframe=timeframe
        )
        start_ms = None if latest is None else latest + timeframe_to_ms(timeframe)
        return await self.download(
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start=start_ms,
            end=None,
        )

    def status(self, *, symbol: str | None = None, timeframe: str | None = None) -> dict:
        settings = load_settings()
        payload: dict = {
            "storage": settings.market_data.storage,
            "directory": settings.market_data.directory,
        }
        if symbol and timeframe:
            exchange = settings.exchange.name
            payload.update(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "count": self.store.count(
                        exchange=exchange, symbol=symbol, timeframe=timeframe
                    ),
                    "latest_timestamp": self.store.latest_timestamp(
                        exchange=exchange, symbol=symbol, timeframe=timeframe
                    ),
                }
            )
        return payload

    def inspect(self, *, exchange: str, symbol: str, timeframe: str) -> dict:
        return self.service.inspect(exchange=exchange, symbol=symbol, timeframe=timeframe).as_dict()

    def validate(self, *, exchange: str, symbol: str, timeframe: str, strict: bool = False) -> dict:
        report = self.service.validate(exchange=exchange, symbol=symbol, timeframe=timeframe, strict=strict)
        return report.as_dict()


__all__ = ["DataService"]