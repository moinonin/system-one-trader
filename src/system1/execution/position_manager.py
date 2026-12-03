"""Position manager: lifecycle, exits, exchange-side protection (Spec §7.3, §7.4)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from system1.core.events import EventBus, ExitTriggered, PositionClosed, PositionOpened
from system1.exchange.base import ExchangeAdapter
from system1.execution.engine import ExecutionEngine
from system1.execution.orders import OrderInstruction
from system1.models.contracts import PositionDecision
from system1.risk import RiskEngine


@dataclass
class PositionState:
    trade_id: str
    symbol: str
    side: str
    quantity: Decimal
    entry_price: Decimal
    leverage: Decimal
    stop_loss: Decimal | None
    take_profit: Decimal | None
    unrealized_pnl_pct: float = 0.0
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    elapsed_minutes: float = 0.0
    elapsed_bars: float = 0.0
    dist_to_stop_pct: float = 0.0
    entry_slippage_bps: float = 0.0
    partial_fill_ratio: float = 0.0


class PositionManager:
    def __init__(
        self,
        engine: ExecutionEngine,
        risk_engine: RiskEngine,
        adapter: ExchangeAdapter,
        bus: EventBus,
    ) -> None:
        self.engine = engine
        self.risk_engine = risk_engine
        self.adapter = adapter
        self.bus = bus

    async def open_position(
        self,
        *,
        trade_id: str,
        symbol: str,
        side: str,  # long / short
        stake: Decimal,
        leverage: Decimal,
        stop_loss: Decimal | None = None,
        take_profit: Decimal | None = None,
    ) -> None:
        instruction = OrderInstruction(
            trade_id=trade_id,
            symbol=symbol,
            side="buy" if side == "long" else "sell",
            order_type="market",
            amount=stake,
            reduce_only=False,
        )
        context = await self._risk_context(symbol)
        ticker = await self.adapter.get_ticker(symbol)
        mark = Decimal(str(ticker.get("last") or ticker.get("mark") or 0))
        await self.engine.execute(
            instruction,
            leverage=leverage,
            entry_price=mark if mark > 0 else None,
            is_long=side == "long",
            **context,
        )
        self.bus.publish_nowait(
            PositionOpened(trade_id=trade_id, payload={"symbol": symbol, "side": side})
        )

    async def evaluate_and_execute(
        self,
        decision: PositionDecision,
        *,
        position: PositionState,
        ohlcv: list[list[float]],
        context: dict[str, Any] | None = None,
    ) -> None:
        """Evaluate position decision and execute if approved."""
        if decision.action == "HOLD":
            return

        self.bus.publish_nowait(
            ExitTriggered(trade_id=decision.trade_id, payload=decision.to_dict())
        )

        if decision.action == "EXIT":
            await self.close_position(
                symbol=decision.symbol,
                trade_id=decision.trade_id,
                portion=Decimal("1.0"),
                reason="model_exit",
            )
        elif decision.action == "REDUCE_POSITION":
            # Reduce by 50% as default; could be parameterized
            await self.close_position(
                symbol=decision.symbol,
                trade_id=decision.trade_id,
                portion=Decimal("0.5"),
                reason="model_reduce",
            )
        elif decision.action == "INCREASE_POSITION":
            await self.increase_position(
                symbol=decision.symbol,
                trade_id=decision.trade_id,
                quantity=position.quantity * Decimal("0.25"),
                leverage=position.leverage,
            )

    async def close_position(
        self,
        *,
        symbol: str,
        trade_id: str,
        portion: Decimal = Decimal("1.0"),
        reason: str = "manual",
    ) -> None:
        """Close a position with reduce-only semantics."""
        # Fetch exchange-confirmed position
        positions = await self.adapter.get_positions(symbol)
        exchange_pos = next((p for p in positions if p.symbol == symbol), None)
        if exchange_pos is None:
            raise ValueError(f"no exchange position for {symbol}")

        qty = exchange_pos.quantity * portion
        if qty <= 0:
            return

        instruction = OrderInstruction(
            trade_id=trade_id,
            symbol=symbol,
            side="sell" if exchange_pos.side == "LONG" else "buy",
            order_type="market",
            amount=qty,
            reduce_only=True,
        )
        await self.engine.execute(
            instruction,
            leverage=exchange_pos.leverage or Decimal("1"),
            entry_price=exchange_pos.mark_price or exchange_pos.entry_price,
            is_long=exchange_pos.side == "LONG",
            **await self._risk_context(symbol),
        )
        self.bus.publish_nowait(
            PositionClosed(
                trade_id=trade_id,
                payload={"symbol": symbol, "reason": reason, "portion": float(portion)}
            )
        )

    async def increase_position(
        self,
        *,
        symbol: str,
        trade_id: str,
        quantity: Decimal,
        leverage: Decimal,
    ) -> None:
        """Add to an existing position with the same side (Spec §7.3)."""
        positions = await self.adapter.get_positions(symbol)
        exchange_pos = next((p for p in positions if p.symbol == symbol), None)
        if exchange_pos is None:
            raise ValueError(f"no exchange position for {symbol}")
        if quantity <= 0:
            return
        instruction = OrderInstruction(
            trade_id=trade_id,
            symbol=symbol,
            side="buy" if exchange_pos.side == "LONG" else "sell",
            order_type="market",
            amount=quantity,
            reduce_only=False,
        )
        await self.engine.execute(
            instruction,
            leverage=leverage,
            entry_price=exchange_pos.mark_price or exchange_pos.entry_price,
            is_long=exchange_pos.side == "LONG",
            **await self._risk_context(symbol),
        )
        self.bus.publish_nowait(
            PositionOpened(
                trade_id=trade_id,
                payload={"symbol": symbol, "side": exchange_pos.side.lower(), "added": True},
            )
        )

    async def verify_exchange_stops(self, symbol: str) -> bool:
        """Verify exchange-side stop/reduce-only coverage for the open position."""
        positions = await self.adapter.get_positions(symbol)
        if not positions:
            return True
        open_orders = await self.adapter.get_open_orders(symbol)
        for pos in positions:
            covered = any(
                order.reduce_only
                or "stop" in (order.order_type or "").lower()
                or "stop" in str(order.raw.get("info", {})).lower()
                for order in open_orders
                if order.symbol == pos.symbol
            )
            if not covered:
                return False
        return True

    async def _risk_context(self, symbol: str | None = None) -> dict[str, Any]:
        """Build real account risk context from the exchange."""
        positions = await self.adapter.get_positions(symbol)
        balances = await self.adapter.get_balance()
        balance = next((b for b in balances if b.asset in {"USDT", "USD"}), None)
        equity = balance.total if balance else Decimal("0")
        exposure = sum(
            (p.mark_price or p.entry_price) * p.quantity for p in positions
        )
        pair_exposure = sum(
            (p.mark_price or p.entry_price) * p.quantity
            for p in positions
            if symbol is None or p.symbol == symbol
        )
        unrealized = sum((p.unrealized_pnl or Decimal("0")) for p in positions)
        return {
            "available_balance": balance.free if balance else Decimal("0"),
            "open_positions": len(positions),
            "current_exposure": exposure,
            "daily_pnl": unrealized,
            "max_drawdown": Decimal("0"),
            "consecutive_losses": 0,
            "pair_exposure": pair_exposure,
            "equity": equity + unrealized,
        }


__all__ = ["PositionManager", "PositionState"]