"""Order repository with idempotency and duplicate-event protection."""
from __future__ import annotations

import uuid
from decimal import Decimal

from sqlalchemy import select

from system1.persistence.models import Order, OrderEvent, utcnow
from system1.persistence.repositories.base import Repository


class OrderRepository(Repository[Order]):
    model = Order

    def create(
        self,
        *,
        exchange: str,
        symbol: str,
        side: str,
        order_type: str,
        amount: Decimal,
        price: Decimal | None = None,
        trade_id: str | None = None,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        trading_mode: str = "paper",
        status: str = "CREATED",
    ) -> Order:
        order = Order(
            id=str(uuid.uuid4()),
            trade_id=trade_id,
            exchange=exchange,
            client_order_id=client_order_id or f"s1-{uuid.uuid4().hex}",
            symbol=symbol,
            side=side,
            order_type=order_type,
            amount=amount,
            price=price,
            remaining=amount,
            reduce_only=reduce_only,
            trading_mode=trading_mode,
            status=status,
        )
        return self.add(order)

    def by_client_order_id(self, client_order_id: str) -> Order | None:
        return self.session.scalar(
            select(Order).where(Order.client_order_id == client_order_id)
        )

    def open_orders(self, symbol: str | None = None) -> list[Order]:
        terminal = {"FILLED", "CANCELLED", "REJECTED", "EXPIRED", "FAILED"}
        stmt = select(Order).where(Order.status.notin_(terminal))
        if symbol:
            stmt = stmt.where(Order.symbol == symbol)
        return list(self.session.scalars(stmt))

    def list_orders(self, *, status: str | None = None, limit: int | None = None) -> list[Order]:
        stmt = select(Order).order_by(Order.created_at.desc())
        if status:
            stmt = stmt.where(Order.status == status)
        if limit:
            stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt))

    def apply_exchange_state(
        self,
        order: Order,
        *,
        status: str | None = None,
        filled: Decimal | None = None,
        average_price: Decimal | None = None,
        exchange_order_id: str | None = None,
    ) -> Order:
        if status:
            order.status = status
        if filled is not None:
            order.filled = filled
            order.remaining = max(Decimal("0"), order.amount - filled)
        if average_price is not None:
            order.average_price = average_price
            order.cost = filled * average_price if filled is not None else order.cost
        if exchange_order_id:
            order.exchange_order_id = exchange_order_id
        if order.status == "FILLED" and order.filled_at is None:
            order.filled_at = utcnow()
        order.updated_at = utcnow()
        self.session.flush()
        return order

    def record_event(
        self,
        order: Order,
        *,
        event_type: str,
        exchange_event_id: str | None = None,
        payload: dict | None = None,
    ) -> OrderEvent | None:
        """Record an exchange event once; duplicates return None."""
        if exchange_event_id is not None:
            exists = self.session.scalar(
                select(OrderEvent).where(
                    OrderEvent.exchange == order.exchange,
                    OrderEvent.exchange_event_id == exchange_event_id,
                )
            )
            if exists is not None:
                return None
        event = OrderEvent(
            order_id=order.id,
            exchange=order.exchange,
            exchange_event_id=exchange_event_id,
            event_type=event_type,
            payload=payload or {},
        )
        self.session.add(event)
        self.session.flush()
        return event
