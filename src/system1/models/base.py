"""Swappable System 1 model interface (Spec §2.1, §4.1)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from system1.models.contracts import EntryDecision, PositionDecision


class ModelUnavailable(RuntimeError):
    """No model is loaded/activated; never substitute arbitrary rules."""


class System1Model(ABC):
    """Any model implementation (sklearn, GBDT, NN, RL) must satisfy this."""

    name: str
    version: str
    feature_version: str

    @abstractmethod
    def evaluate_entry(
        self,
        *,
        symbol: str,
        timeframe: str,
        ohlcv: Sequence[Sequence[float]],
        context: dict[str, Any] | None = None,
        base_stake: float = 100.0,
        default_leverage: float = 1.0,
    ) -> EntryDecision: ...

    @abstractmethod
    def evaluate_position(
        self,
        *,
        trade_id: str,
        symbol: str,
        ohlcv: Sequence[Sequence[float]],
        position_state: dict[str, Any],
        context: dict[str, Any] | None = None,
        timeframe: str = "15m",
    ) -> PositionDecision: ...


__all__ = ["ModelUnavailable", "System1Model"]
