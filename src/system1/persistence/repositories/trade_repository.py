"""Trade repository: lifecycle of a position."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import select

from system1.persistence.models import Trade, TradeEvent, utcnow
from system1.persistence.repositories.base import Repository


class TradeRepository(Repository[Trade]):
    model = Trade

    def create(
        self,
        *,
        trade_id: str,
        exchange: str,
        symbol: str,
        side: str,
        entry_price: Decimal,
        quantity: Decimal,
        stake_amount: Decimal,
        leverage: Decimal = Decimal("1"),
        timeframe: str = "15m",
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
        trading_mode: str = "paper",
        open_date: datetime | None = None,
    ) -> Trade:
        trade = Trade(
            id=trade_id,
            exchange=exchange,
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            quantity=quantity,
            stake_amount=stake_amount,
            leverage=leverage,
            timeframe=timeframe,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trading_mode=trading_mode,
            open_date=open_date or utcnow(),
        )
        return self.add(trade)

    def record_event(self, trade_id: str, event_type: str, payload: dict | None = None) -> TradeEvent:
        event = TradeEvent(trade_id=trade_id, event_type=event_type, payload=payload or {})
        self.session.add(event)
        self.session.flush()
        return event

    def close(
        self,
        trade_id: str,
        *,
        exit_price: Decimal,
        realized_profit: Decimal,
        fees: Decimal = Decimal("0"),
        exit_reason: str = "manual",
    ) -> Trade:
        trade = self.get(trade_id)
        if trade is None:
            raise KeyError(f"trade {trade_id} not found")
        if not trade.is_open:
            raise ValueError(f"trade {trade_id} is already closed")
        trade.is_open = False
        trade.exit_price = exit_price
        trade.realized_profit = realized_profit
        trade.fees = (trade.fees or Decimal("0")) + fees
        trade.exit_reason = exit_reason
        trade.close_date = utcnow()
        self.record_event(
            trade_id,
            "closed",
            {"exit_price": str(exit_price), "realized_profit": str(realized_profit)},
        )
        self.session.flush()
        return trade

    def get_open(self, symbol: str | None = None) -> list[Trade]:
        stmt = select(Trade).where(Trade.is_open.is_(True))
        if symbol:
            stmt = stmt.where(Trade.symbol == symbol)
        return list(self.session.scalars(stmt))

    def list_trades(self, *, open_only: bool = False, limit: int | None = None) -> list[Trade]:
        stmt = select(Trade).order_by(Trade.open_date.desc())
        if open_only:
            stmt = stmt.where(Trade.is_open.is_(True))
        if limit:
            stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt))

    def realised_pnl(self) -> Decimal:
        total = Decimal("0")
        for trade in self.session.scalars(select(Trade).where(Trade.is_open.is_(False))):
            total += trade.realized_profit or Decimal("0")
        return total

    def total_fees(self) -> Decimal:
        total = Decimal("0")
        for trade in self.session.scalars(select(Trade)):
            total += (trade.fees or Decimal("0")) + (trade.funding_fees or Decimal("0"))
        return total
