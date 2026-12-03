"""Paper broker simulating order execution (Spec §21 Phase 6)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from system1.execution.orders import Order, OrderInstruction
from system1.exchange.base import OrderInfo


class PaperBroker:
    def __init__(
        self,
        *,
        starting_balance: Decimal = Decimal("10000"),
        taker_fee: Decimal = Decimal("0.00055"),
        slippage_bps: Decimal = Decimal("2"),
    ) -> None:
        self.balance = starting_balance
        self.taker_fee = taker_fee
        self.slippage_bps = slippage_bps
        self.open_orders: dict[str, Order] = {}
        self.positions: dict[str, dict] = {}
        self.fills: list[dict] = []

    async def submit(self, instruction: OrderInstruction, mark_price: Decimal) -> Order:
        order_id = instruction.idempotency_key or f"paper-{len(self.open_orders) + len(self.fills)}"
        order = Order(
            id=order_id,
            client_order_id=instruction.client_order_id or order_id,
            trade_id=instruction.trade_id,
            exchange="paper",
            symbol=instruction.symbol,
            side=instruction.side,
            order_type=instruction.order_type,
            amount=instruction.amount,
            price=instruction.price,
            remaining=instruction.amount,
            reduce_only=instruction.reduce_only,
            trading_mode="paper",
        )
        order.transition("VALIDATED")
        order.transition("SUBMITTED")
        order.transition("ACKNOWLEDGED")

        # Simulate fill
        if instruction.order_type == "market":
            if instruction.side == "buy":
                fill_price = mark_price * (Decimal("1") + self.slippage_bps / Decimal("10000"))
            else:
                fill_price = mark_price * (Decimal("1") - self.slippage_bps / Decimal("10000"))
        elif instruction.order_type == "limit" and instruction.price:
            if instruction.side == "buy" and mark_price <= instruction.price:
                fill_price = instruction.price
            elif instruction.side == "sell" and mark_price >= instruction.price:
                fill_price = instruction.price
            else:
                self.open_orders[order.id] = order
                return order
        else:
            self.open_orders[order.id] = order
            return order

        order.average_price = fill_price
        order.apply_fill(order.amount, fill_price, fill_price * order.amount * self.taker_fee)
        self.fills.append(order.as_dict())
        return order

    async def cancel(self, order_id: str) -> bool:
        if order_id in self.open_orders:
            order = self.open_orders.pop(order_id)
            order.transition("CANCELLED")
            return True
        return False

    def get_position(self, symbol: str) -> dict | None:
        return self.positions.get(symbol)

    def update_position(self, symbol: str, side: str, qty: Decimal, entry: Decimal) -> None:
        if qty == 0:
            self.positions.pop(symbol, None)
        else:
            self.positions[symbol] = {
                "symbol": symbol,
                "side": side,
                "quantity": qty,
                "entry_price": entry,
            }

    def get_balance(self) -> Decimal:
        return self.balance

    def apply_funding(self, rate: Decimal) -> None:
        """Charge funding on open positions at the given periodic rate."""
        for position in self.positions.values():
            notional = position["entry_price"] * position["quantity"]
            funding = notional * rate
            if position["side"] == "long":
                self.balance -= funding
            else:
                self.balance += funding
            self.fills.append(
                {
                    "type": "funding",
                    "symbol": position.get("symbol"),
                    "side": position["side"],
                    "rate": str(rate),
                    "amount": str(funding),
                }
            )


__all__ = ["PaperBroker"]