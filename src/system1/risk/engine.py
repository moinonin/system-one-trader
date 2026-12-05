"""Risk limits model (Spec §5)."""
from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class RiskLimits(BaseModel):
    max_open_positions: int = Field(default=3, ge=0)
    max_stake_per_trade: float = Field(default=100.0, gt=0)
    max_total_exposure_pct: float = Field(default=30.0, ge=0)
    max_leverage: float = Field(default=3.0, ge=1.0, le=125.0)
    max_daily_loss_pct: float = Field(default=2.0, ge=0.0)
    max_drawdown_pct: float = Field(default=10.0, ge=0.0)
    max_consecutive_losses: int = Field(default=5, ge=0)
    # After the streak limit is reached, entries stay blocked until the most
    # recent loss is older than this cool-down.  A zero value keeps the legacy
    # behaviour (the streak can only reset on a win, which deadlocks the loop).
    max_consecutive_loss_cooldown_minutes: int = Field(default=240, ge=0)
    max_exposure_per_pair_pct: float = Field(default=10.0, ge=0)
    min_confidence: float = Field(default=0.48, ge=0.0, le=1.0)
    min_expected_return: float = Field(default=0.0)
    min_reward_risk: float = Field(default=1.0, ge=0.0)
    min_available_balance: float = Field(default=0.0, ge=0.0)
    liquidation_buffer_pct: float = Field(default=5.0, ge=0.0)
    max_order_size: float = Field(default=1000.0, gt=0)
    enable_kill_switch: bool = True
    allow_emergency_liquidation: bool = False


class RiskAssessment(BaseModel):
    approved: bool
    reason_codes: list[str] = Field(default_factory=list)
    risk_metrics: dict[str, float] = Field(default_factory=dict)


REASON_MAP: dict[str, str] = {
    "max_open_positions": "MAX_OPEN_POSITIONS_EXCEEDED",
    "max_stake": "STAKE_EXCEEDS_LIMIT",
    "max_exposure": "TOTAL_EXPOSURE_EXCEEDS_LIMIT",
    "max_leverage": "LEVERAGE_EXCEEDS_LIMIT",
    "max_daily_loss": "DAILY_LOSS_LIMIT_REACHED",
    "max_drawdown": "DRAWDOWN_LIMIT_REACHED",
    "consecutive_losses": "CONSECUTIVE_LOSSES_LIMIT",
    "pair_exposure": "PAIR_EXPOSURE_EXCEEDS_LIMIT",
    "min_confidence": "CONFIDENCE_BELOW_THRESHOLD",
    "min_return": "EXPECTED_RETURN_BELOW_MINIMUM",
    "min_reward_risk": "REWARD_RISK_BELOW_MINIMUM",
    "min_balance": "INSUFFICIENT_AVAILABLE_BALANCE",
    "liquidation_risk": "LIQUIDATION_DISTANCE_INSUFFICIENT",
    "max_order_size": "ORDER_SIZE_EXCEEDS_LIMIT",
    "kill_switch": "KILL_SWITCH_ACTIVE",
    "no_active_model": "NO_ACTIVE_MODEL",
}


class RiskEngine:
    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self._kill_switch = False
        self._kill_reason: str | None = None

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch

    def activate_kill_switch(self, reason: str) -> None:
        self._kill_switch = True
        self._kill_reason = reason

    def deactivate_kill_switch(self) -> None:
        self._kill_switch = False
        self._kill_reason = None

    def evaluate(
        self,
        *,
        action: str,
        confidence: float,
        expected_return: float,
        estimated_risk: float,
        stake: float,
        leverage: float,
        symbol: str,
        open_positions: int,
        current_exposure: float,
        daily_pnl: float,
        max_drawdown: float,
        consecutive_losses: int,
        pair_exposure: float,
        available_balance: float,
        equity: float,
        is_long: bool | None = None,
        liquidation_price: float | None = None,
        entry_price: float | None = None,
        stop_loss_pct: float | None = None,
        take_profit_pct: float | None = None,
        uses_new_slot: bool = True,
    ) -> RiskAssessment:
        """Evaluate an action against every configured limit.

        ``uses_new_slot=False`` marks an action that grows an EXISTING
        position (e.g. the Position Head's INCREASE_POSITION): it does not
        consume a new slot, so the ``max_open_positions`` diversification cap
        is skipped, while every capital limit (per-trade stake, order size,
        total and per-pair exposure) still applies to the increment.
        """
        if self._kill_switch:
            return RiskAssessment(approved=False, reason_codes=["KILL_SWITCH_ACTIVE"])

        reason_codes: list[str] = []
        if stop_loss_pct is not None and stop_loss_pct > 0 and take_profit_pct is not None:
            reward_risk = take_profit_pct / stop_loss_pct
        elif estimated_risk > 0:
            reward_risk = expected_return / estimated_risk
        else:
            reward_risk = 0.0

        if action != "DO_NOTHING" and action != "HOLD":
            if confidence < self.limits.min_confidence:
                reason_codes.append(REASON_MAP["min_confidence"])
            if expected_return < self.limits.min_expected_return:
                reason_codes.append(REASON_MAP["min_return"])
            if (stop_loss_pct is not None and stop_loss_pct > 0) or estimated_risk > 0:
                if reward_risk < self.limits.min_reward_risk:
                    reason_codes.append(REASON_MAP["min_reward_risk"])
            if stake > self.limits.max_stake_per_trade:
                reason_codes.append(REASON_MAP["max_stake"])
            if leverage > self.limits.max_leverage:
                reason_codes.append(REASON_MAP["max_leverage"])
            if uses_new_slot and open_positions >= self.limits.max_open_positions:
                reason_codes.append(REASON_MAP["max_open_positions"])
            if current_exposure + stake > equity * (self.limits.max_total_exposure_pct / 100.0):
                reason_codes.append(REASON_MAP["max_exposure"])
            if pair_exposure + stake > equity * (self.limits.max_exposure_per_pair_pct / 100.0):
                reason_codes.append(REASON_MAP["pair_exposure"])
            if available_balance < self.limits.min_available_balance:
                reason_codes.append(REASON_MAP["min_balance"])
            if stake > self.limits.max_order_size:
                reason_codes.append(REASON_MAP["max_order_size"])
            if daily_pnl <= -abs(equity * self.limits.max_daily_loss_pct / 100.0):
                reason_codes.append(REASON_MAP["max_daily_loss"])
            if max_drawdown >= self.limits.max_drawdown_pct:
                reason_codes.append(REASON_MAP["max_drawdown"])
            if consecutive_losses >= self.limits.max_consecutive_losses:
                reason_codes.append(REASON_MAP["consecutive_losses"])
            if liquidation_price is not None and entry_price is not None:
                buffer = abs(entry_price - liquidation_price) / entry_price * 100.0
                if buffer < self.limits.liquidation_buffer_pct:
                    reason_codes.append(REASON_MAP["liquidation_risk"])

        return RiskAssessment(
            approved=not reason_codes,
            reason_codes=reason_codes,
            risk_metrics={
                "stake": stake,
                "leverage": leverage,
                "expected_return": expected_return,
                "estimated_risk": estimated_risk,
                "reward_risk": reward_risk,
            },
        )


__all__ = [
    "REASON_MAP",
    "RiskAssessment",
    "RiskEngine",
    "RiskLimits",
]