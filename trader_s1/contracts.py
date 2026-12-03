"""Versioned System 1 input/output contracts and strict validators (Spec §4.3)."""
from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

EntryAction = Literal["GO_LONG", "GO_SHORT", "DO_NOTHING"]
PositionAction = Literal["HOLD", "EXIT", "REDUCE_POSITION", "INCREASE_POSITION"]

VALID_ENTRY_ACTIONS: frozenset[str] = frozenset({"GO_LONG", "GO_SHORT", "DO_NOTHING"})
VALID_POSITION_ACTIONS: frozenset[str] = frozenset(
    {"HOLD", "EXIT", "REDUCE_POSITION", "INCREASE_POSITION"}
)


class DecisionValidationError(ValueError):
    """Raised when a System 1 prediction violates Spec §4.3 output constraints."""


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class EntryDecision:
    symbol: str
    timeframe: str
    action: EntryAction
    confidence: float
    probability_profitable: float
    expected_return: float
    estimated_risk: float
    recommended_stake: float
    recommended_leverage: float
    recommended_stop_loss: float
    recommended_take_profit: float
    # Point-in-time (high - low) / open of the last CLOSED bar at decision time.
    # Zero-leakage: derived from closed candles only, never max/min_rate.
    entry_range_pct: float = 0.0
    model_name: str = "trader-s1"
    model_version: str = "1.0.0"
    feature_version: str = "1.0.0"
    reason_codes: list[str] = field(default_factory=list)
    action_probabilities: dict[str, float] = field(default_factory=dict)
    inference_latency_ms: float = 0.0
    decision_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=_utc_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PositionDecision:
    trade_id: str
    symbol: str
    action: PositionAction
    confidence: float
    expected_remaining_return: float
    recommended_stop_loss: float
    recommended_take_profit: float
    model_name: str = "trader-s1"
    model_version: str = "1.0.0"
    feature_version: str = "1.0.0"
    reason_codes: list[str] = field(default_factory=list)
    action_probabilities: dict[str, float] = field(default_factory=dict)
    inference_latency_ms: float = 0.0
    decision_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=_utc_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_finite(name: str, val: float) -> None:
    if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise DecisionValidationError(f"Non-finite field: {name}={val!r}")


def validate_entry_decision(d: EntryDecision) -> EntryDecision:
    """Enforce Spec §4.3 validation rules before any prediction leaves System 1."""
    if not d.symbol or not d.symbol.strip():
        raise DecisionValidationError("Empty symbol")
    if not d.timeframe or not d.timeframe.strip():
        raise DecisionValidationError("Empty timeframe")
    if d.action not in VALID_ENTRY_ACTIONS:
        raise DecisionValidationError(f"Invalid entry action: {d.action!r}")
    if not d.model_version or not d.feature_version:
        raise DecisionValidationError("Missing model_version or feature_version")
    if not d.timestamp:
        raise DecisionValidationError("Missing timestamp")

    for name in (
        "confidence",
        "probability_profitable",
        "expected_return",
        "estimated_risk",
        "recommended_stake",
        "recommended_leverage",
        "recommended_stop_loss",
        "recommended_take_profit",
        "entry_range_pct",
        "inference_latency_ms",
    ):
        _check_finite(name, getattr(d, name))

    if not (0.0 <= d.confidence <= 1.0):
        raise DecisionValidationError(f"confidence out of [0,1]: {d.confidence}")
    if getattr(d, "entry_range_pct", 0.0) < 0.0:
        raise DecisionValidationError(f"Negative entry_range_pct: {d.entry_range_pct}")
    if not (0.0 <= d.probability_profitable <= 1.0):
        raise DecisionValidationError(
            f"probability_profitable out of [0,1]: {d.probability_profitable}"
        )
    if d.estimated_risk < 0.0:
        raise DecisionValidationError(f"Negative estimated_risk: {d.estimated_risk}")
    if d.recommended_stake < 0.0:
        raise DecisionValidationError(f"Negative recommended_stake: {d.recommended_stake}")
    if d.recommended_leverage < 1.0 or d.recommended_leverage > 50.0:
        raise DecisionValidationError(f"Invalid leverage: {d.recommended_leverage}")
    if not (0.0005 <= d.recommended_stop_loss <= 0.50):
        raise DecisionValidationError(f"Invalid stop_loss: {d.recommended_stop_loss}")
    if not (0.0005 <= d.recommended_take_profit <= 1.00):
        raise DecisionValidationError(f"Invalid take_profit: {d.recommended_take_profit}")
    return d


def validate_position_decision(d: PositionDecision) -> PositionDecision:
    """Enforce Spec §4.3 position-management output validation."""
    if not d.trade_id or not str(d.trade_id).strip():
        raise DecisionValidationError("Empty trade_id")
    if not d.symbol or not d.symbol.strip():
        raise DecisionValidationError("Empty symbol")
    if d.action not in VALID_POSITION_ACTIONS:
        raise DecisionValidationError(f"Invalid position action: {d.action!r}")
    if not d.model_version or not d.feature_version:
        raise DecisionValidationError("Missing model_version or feature_version")

    for name in (
        "confidence",
        "expected_remaining_return",
        "recommended_stop_loss",
        "recommended_take_profit",
        "inference_latency_ms",
    ):
        _check_finite(name, getattr(d, name))

    if not (0.0 <= d.confidence <= 1.0):
        raise DecisionValidationError(f"confidence out of [0,1]: {d.confidence}")
    if not (0.0005 <= d.recommended_stop_loss <= 0.50):
        raise DecisionValidationError(f"Invalid stop_loss: {d.recommended_stop_loss}")
    if not (0.0005 <= d.recommended_take_profit <= 1.00):
        raise DecisionValidationError(f"Invalid take_profit: {d.recommended_take_profit}")
    return d
