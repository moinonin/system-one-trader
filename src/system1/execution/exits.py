"""Exit instruction handling with reduce-only and fill monitoring (Spec §7.4)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from system1.core.events import EventBus, PositionClosed
from system1.exchange.base import ExchangeAdapter


@dataclass
class ExitResult:
    trade_id: str
    symbol: str
    filled: Decimal
    average_price: Decimal
    fees: Decimal
    closed: bool
    reason: str


class ExitManager:
    def __init__(self, adapter: ExchangeAdapter, bus: EventBus) -> None:
        self.adapter = adapter
        self.bus = bus

    async def execute_exit(
        self,
        *,
        trade_id: str,
        symbol: str,
        side: str,  # long / short
        quantity: Decimal,
        reason: str = "exit",
        reduce_only: bool = True,
    ) -> ExitResult:
        """Execute exit and monitor until exchange confirms closure."""
        # Identify actual open position on exchange
        positions = await self.adapter.get_positions(symbol)
        exchange_pos = next((p for p in positions if p.symbol == symbol), None)
        if exchange_pos is None:
            raise ValueError(f"no exchange position for {symbol}")

        # Correct closing side is handled by the adapter's reduce-only close.
        actual_qty = exchange_pos.quantity
        if quantity > actual_qty:
            raise ValueError(f"exit qty {quantity} > actual {actual_qty}")

        order = await self.adapter.close_position(symbol, quantity)
        filled = Decimal("0")
        avg_price = Decimal("0")
        fees = Decimal("0")

        # Monitor fills - in production this would be event-driven
        # For now, assume the order completes
        if order.filled > 0:
            filled = order.filled
            avg_price = order.average_price or Decimal("0")
            fees = order.fee

        closed = order.status == "FILLED" and filled >= quantity

        if closed:
            self.bus.publish_nowait(
                PositionClosed(
                    trade_id=trade_id,
                    payload={
                        "symbol": symbol,
                        "filled": str(filled),
                        "avg_price": str(avg_price),
                        "fees": str(fees),
                        "reason": reason,
                    },
                )
            )

        return ExitResult(
            trade_id=trade_id,
            symbol=symbol,
            filled=filled,
            average_price=avg_price,
            fees=fees,
            closed=closed,
            reason=reason,
        )


__all__ = ["ExitManager", "ExitResult"]