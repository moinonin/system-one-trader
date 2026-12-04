"""Backtest execution simulation (Spec §9.2)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from system1.execution.accounting import fill_fee, slipped_fill_price


class SimulatedOrder:
    def __init__(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str,
        amount: Decimal,
        price: Decimal | None,
        reduce_only: bool = False,
    ) -> None:
        self.symbol = symbol
        self.side = side
        self.order_type = order_type
        self.amount = amount
        self.price = price
        self.reduce_only = reduce_only
        self.filled = Decimal("0")
        self.status = "SUBMITTED"


class PaperBroker:
    """Simulated broker for paper/backtest mode."""

    def __init__(
        self,
        taker_fee: Decimal = Decimal("0.00055"),
        slippage_bps: Decimal = Decimal("2"),
        funding_rate: Decimal = Decimal("0"),
    ) -> None:
        self.taker_fee = taker_fee
        self.slippage_bps = slippage_bps
        self.funding_rate = funding_rate
        self.orders: list[SimulatedOrder] = []
        self.fills: list[dict] = []

    def submit(self, order: SimulatedOrder, current_price: Decimal) -> None:
        order.status = "FILLED"
        fill_price = current_price
        if order.order_type == "market":
            fill_price = slipped_fill_price(
                current_price, side=order.side, slippage_bps=self.slippage_bps
            )
            order.filled = order.amount
        elif order.order_type == "limit":
            if order.side == "buy" and current_price <= order.price:
                fill_price = order.price
                order.filled = order.amount
            elif order.side == "sell" and current_price >= order.price:
                fill_price = order.price
                order.filled = order.amount
            else:
                fill_price = current_price
                order.filled = Decimal("0")
        else:
            fill_price = current_price
            order.filled = Decimal("0")

        if order.filled > 0:
            fee = fill_fee(fill_price, order.filled, self.taker_fee)
            self.fills.append(
                {
                    "symbol": order.symbol,
                    "side": order.side,
                    "qty": float(order.filled),
                    "price": float(fill_price),
                    "fee": float(fee),
                    "reduce_only": order.reduce_only,
                }
            )


__all__ = ["PaperBroker", "SimulatedOrder"]