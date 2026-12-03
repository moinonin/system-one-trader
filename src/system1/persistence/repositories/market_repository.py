"""Market metadata repository."""
from __future__ import annotations

from decimal import Decimal

from sqlalchemy import select

from system1.persistence.models import Market
from system1.persistence.repositories.base import Repository


class MarketRepository(Repository[Market]):
    model = Market

    def upsert(self, *, exchange: str, symbol: str, **fields: object) -> Market:
        market = self.session.scalar(
            select(Market).where(Market.exchange == exchange, Market.symbol == symbol)
        )
        if market is None:
            market = Market(exchange=exchange, symbol=symbol, **fields)
            self.session.add(market)
        else:
            for key, value in fields.items():
                if hasattr(market, key):
                    setattr(market, key, value)
        self.session.flush()
        return market

    def find(self, exchange: str, symbol: str) -> Market | None:
        return self.session.scalar(
            select(Market).where(Market.exchange == exchange, Market.symbol == symbol)
        )

    def list_markets(self, exchange: str | None = None) -> list[Market]:
        stmt = select(Market).order_by(Market.symbol)
        if exchange:
            stmt = stmt.where(Market.exchange == exchange)
        return list(self.session.scalars(stmt))
