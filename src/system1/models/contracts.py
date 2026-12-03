"""Platform System 1 decision contracts (Spec §4.3)."""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from system1.core.enums import EntryAction, PositionAction

DecisionValidationError = ValueError


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class _DecisionBase(BaseModel):
    model_config = ConfigDict(extra="allow", use_enum_values=True)

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=_iso_now)
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    model_name: str = "system1"
    model_version: str = "1.0.0"
    feature_version: str = "1.0.0"
    reason_codes: list[str] = Field(default_factory=list)
    action_probabilities: dict[str, float] = Field(default_factory=dict)
    inference_latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @field_validator("timestamp")
    @classmethod
    def _valid_timestamp(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise DecisionValidationError(f"invalid decision timestamp: {value!r}") from exc
        return value

    @field_validator("action_probabilities")
    @classmethod
    def _valid_probabilities(cls, value: dict[str, float]) -> dict[str, float]:
        for key, prob in value.items():
            if not math.isfinite(float(prob)) or not 0.0 <= float(prob) <= 1.0:
                raise DecisionValidationError(
                    f"invalid probability for {key}: {prob!r} (must be finite and in [0,1])"
                )
        return value


class EntryDecision(_DecisionBase):
    symbol: str
    timeframe: str
    action: EntryAction
    probability_profitable: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    expected_return: float = Field(allow_inf_nan=False)
    estimated_risk: float = Field(ge=0.0, allow_inf_nan=False)
    recommended_stake: float = Field(ge=0.0, allow_inf_nan=False)
    recommended_leverage: float = Field(ge=1.0, allow_inf_nan=False)
    recommended_stop_loss: float = Field(ge=0.0, allow_inf_nan=False)
    recommended_take_profit: float = Field(ge=0.0, allow_inf_nan=False)
    # Point-in-time (high - low) / open of the last CLOSED decision bar.
    entry_range_pct: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    trade_id: str | None = None

    @field_validator("symbol")
    @classmethod
    def _valid_symbol(cls, value: str) -> str:
        if not value or "/" not in value:
            raise DecisionValidationError(f"invalid symbol: {value!r}")
        return value

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PositionDecision(_DecisionBase):
    trade_id: str
    symbol: str
    timeframe: str = "15m"
    action: PositionAction
    expected_remaining_return: float = Field(allow_inf_nan=False)
    recommended_stop_loss: float = Field(ge=0.0, allow_inf_nan=False)
    recommended_take_profit: float = Field(ge=0.0, allow_inf_nan=False)

    @field_validator("symbol")
    @classmethod
    def _valid_symbol(cls, value: str) -> str:
        if not value or "/" not in value:
            raise DecisionValidationError(f"invalid symbol: {value!r}")
        return value

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def validate_entry_decision(decision: EntryDecision) -> EntryDecision:
    if decision.action not in {a.value for a in EntryAction}:
        raise DecisionValidationError(f"invalid entry action {decision.action!r}")
    return decision


def validate_position_decision(decision: PositionDecision) -> PositionDecision:
    if decision.action not in {a.value for a in PositionAction}:
        raise DecisionValidationError(f"invalid position action {decision.action!r}")
    return decision


__all__ = [
    "DecisionValidationError",
    "EntryDecision",
    "PositionDecision",
    "validate_entry_decision",
    "validate_position_decision",
]
