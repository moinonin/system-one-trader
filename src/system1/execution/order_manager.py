"""Order manager: submission, cancellation, idempotency, partial fills (Spec §7.1, §7.2)."""
from __future__ import annotations

import uuid
from decimal import Decimal

from system1.core.events import EventBus, OrderFilled, OrderPartiallyFilled, OrderSubmitted
from system1.exchange.base import ExchangeAdapter, OrderInfo
from system1.execution.orders import Order, OrderInstruction, OrderLifecycleError


class OrderManager:
    def __init__(self, adapter: ExchangeAdapter, bus: EventBus | None = None) -> None:
        self.adapter = adapter
        self.bus = bus or EventBus()
        self._idempotency: dict[str, str] = {}  # key -> order_id

    async def submit(self, instruction: OrderInstruction) -> Order:
        """Create, validate, submit to exchange, persist events."""
        order = Order(
            id=str(uuid.uuid4()),
            client_order_id=instruction.client_order_id or f"s1-{uuid.uuid4().hex}",
            trade_id=instruction.trade_id,
            exchange=self.adapter.name,
            symbol=instruction.symbol,
            side=instruction.side,
            order_type=instruction.order_type,
            amount=instruction.amount,
            price=instruction.price,
            remaining=instruction.amount,
            reduce_only=instruction.reduce_only,
            trading_mode=instruction.idempotency_key or "paper",
        )
        order.transition("VALIDATED")
        order.transition("SUBMITTED")

        # Idempotency
        if instruction.idempotency_key:
            if instruction.idempotency_key in self._idempotency:
                raise OrderLifecycleError(
                    f"duplicate idempotency key {instruction.idempotency_key}"
                )
            self._idempotency[instruction.idempotency_key] = order.id

        try:
            exchange_order = await self.adapter.create_order(
                symbol=order.symbol,
                side=order.side,
                order_type=order.order_type,
                amount=order.amount,
                price=order.price,
                reduce_only=order.reduce_only,
                client_order_id=order.client_order_id,
            )
        except Exception as exc:
            order.transition("FAILED")
            raise

        order.exchange_order_id = exchange_order.id
        order.transition("ACKNOWLEDGED")

        self.bus.publish_nowait(
            OrderSubmitted(order_id=order.id, payload=order.__dict__)
        )
        return order

    async def cancel(self, order_id: str, symbol: str | None = None) -> Order:
        order = await self.adapter.get_order(order_id, symbol)
        if order.status in {"FILLED", "CANCELLED", "REJECTED", "EXPIRED", "FAILED"}:
            raise OrderLifecycleError(f"cannot cancel order in status {order.status}")
        await self.adapter.cancel_order(order_id, symbol)
        # Note: actual cancellation is confirmed via exchange event
        return order

    async def refresh(self, order_id: str, symbol: str | None = None) -> OrderInfo:
        return await self.adapter.get_order(order_id, symbol)

    def apply_exchange_state(self, order: Order, info: OrderInfo) -> Order:
        """Apply exchange-confirmed state to local order."""
        if info.status == "FILLED":
            fill_qty = info.filled - order.filled
            fill_price = info.average_price or order.price or Decimal("0")
            if fill_qty > 0:
                order.apply_fill(fill_qty, fill_price)
            if order.status != "FILLED":
                order.transition("FILLED")
            self.bus.publish_nowait(
                OrderFilled(order_id=order.id, payload=info.__dict__)
            )
        elif info.status == "PARTIALLY_FILLED":
            if info.filled > order.filled:
                fill_qty = info.filled - order.filled
                fill_price = info.average_price or order.price or Decimal("0")
                order.apply_fill(fill_qty, fill_price)
                if order.status != "PARTIALLY_FILLED":
                    order.transition("PARTIALLY_FILLED")
                self.bus.publish_nowait(
                    OrderPartiallyFilled(
                        order_id=order.id, filled=fill_qty, payload=info.__dict__
                    )
                )
        elif info.status in {
            "CANCELLED",
            "REJECTED",
            "EXPIRED",
            "FAILED",
        }:
            order.transition(info.status)
        return order


__all__ = ["OrderManager"]