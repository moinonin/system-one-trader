"""Contract tests for the point-in-time entry range pct on ``EntryDecision``."""
from __future__ import annotations

import pytest

from system1.models.contracts import DecisionValidationError, EntryDecision


def _kwargs() -> dict:
    return dict(
        symbol="BTC/USDT:USDT",
        timeframe="15m",
        action="DO_NOTHING",
        confidence=0.5,
        probability_profitable=0.5,
        expected_return=0.0,
        estimated_risk=0.01,
        recommended_stake=0.0,
        recommended_leverage=1.0,
        recommended_stop_loss=0.01,
        recommended_take_profit=0.02,
    )


def test_entry_range_pct_defaults_to_zero_and_round_trips():
    decision = EntryDecision(**_kwargs())
    assert decision.entry_range_pct == 0.0
    gated = EntryDecision(**_kwargs(), entry_range_pct=0.0123)
    assert gated.entry_range_pct == pytest.approx(0.0123)


def test_entry_range_pct_rejects_negative_and_non_finite():
    with pytest.raises(DecisionValidationError):
        EntryDecision(**_kwargs(), entry_range_pct=-0.01)
    with pytest.raises(DecisionValidationError):
        EntryDecision(**_kwargs(), entry_range_pct=float("nan"))
