"""Execution engine orchestration (Spec §7)."""
from __future__ import annotations

from decimal import Decimal
from system1.core.events import EventBus
from system1.exchange.base import ExchangeAdapter
from system1.execution.order_manager import OrderManager
from system1.execution.order_validator import OrderValidator
from system1.execution.orders import Order, OrderInstruction
from system1.risk import RiskAssessment, RiskEngine, RiskLimits


class ExecutionEngine:
    def __init__(
        self,
        adapter: ExchangeAdapter,
        risk_engine: RiskEngine,
        *,
        bus: EventBus | None = None,
        limits: RiskLimits | None = None,
    ) -> None:
        self.adapter = adapter
        self.risk_engine = risk_engine
        self.limits = limits or RiskLimits()
        self.bus = bus or EventBus()
        self.order_manager = OrderManager(adapter, self.bus)
        self.order_validator = OrderValidator(adapter)

    async def execute(
        self,
        instruction: OrderInstruction,
        *,
        available_balance: Decimal,
        open_positions: int,
        current_exposure: Decimal,
        daily_pnl: Decimal,
        max_drawdown: Decimal,
        consecutive_losses: int,
        pair_exposure: Decimal,
        equity: Decimal,
        is_long: bool | None = None,
        liquidation_price: Decimal | None = None,
        entry_price: Decimal | None = None,
        leverage: Decimal = Decimal("1"),
    ) -> tuple[Order, RiskAssessment]:
        """Orchestrate: validate -> risk -> submit -> persist."""
        action = "GO_LONG" if instruction.side == "buy" else "GO_SHORT"
        # Risk evaluation
        assessment = self.risk_engine.evaluate(
            action=action,
            confidence=1.0,  # would come from model decision in practice
            expected_return=0.0,  # would come from model
            estimated_risk=0.0,
            stake=float(instruction.amount),
            leverage=float(leverage),
            symbol=instruction.symbol,
            open_positions=open_positions,
            current_exposure=float(current_exposure),
            daily_pnl=float(daily_pnl),
            max_drawdown=float(max_drawdown),
            consecutive_losses=consecutive_losses,
            pair_exposure=float(pair_exposure),
            available_balance=float(available_balance),
            equity=float(equity),
            is_long=is_long,
            liquidation_price=float(liquidation_price) if liquidation_price else None,
            entry_price=float(entry_price) if entry_price else None,
        )

        # Validate and submit
        await self.order_validator.validate(
            instruction,
            available_balance=available_balance,
            open_positions=open_positions,
            risk_approved=assessment.approved,
            risk_reasons=assessment.reason_codes,
        )

        order = await self.order_manager.submit(instruction)
        return order, assessment


__all__ = ["ExecutionEngine"]