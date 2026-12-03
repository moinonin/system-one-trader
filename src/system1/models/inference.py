"""Inference engine: latency, validation, timeout, no-trade support (Spec §4.4)."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Sequence

from system1.core.exceptions import ModelError
from system1.models.base import ModelUnavailable, System1Model
from system1.models.contracts import (
    EntryDecision,
    PositionDecision,
    validate_entry_decision,
    validate_position_decision,
)


class InferenceEngine:
    def __init__(
        self,
        model: System1Model | None,
        *,
        timeout_ms: int = 100,
        confidence_threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.timeout_ms = timeout_ms
        self.confidence_threshold = confidence_threshold
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="system1-infer")

    def _require_model(self) -> System1Model:
        if self.model is None:
            raise ModelUnavailable("System 1 model is unavailable; no decision can be produced")
        return self.model

    def _run(self, fn, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        future = self._executor.submit(fn, *args, **kwargs)
        try:
            result = future.result(timeout=self.timeout_ms / 1000.0)
        except FutureTimeout as exc:
            raise ModelError(
                f"inference exceeded configured timeout of {self.timeout_ms} ms"
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return result, elapsed_ms

    def evaluate_entry(
        self,
        *,
        symbol: str,
        timeframe: str,
        ohlcv: Sequence[Sequence[float]],
        context: dict[str, Any] | None = None,
        base_stake: float = 100.0,
        default_leverage: float = 1.0,
    ) -> EntryDecision:
        model = self._require_model()
        decision, elapsed_ms = self._run(
            model.evaluate_entry,
            symbol=symbol,
            timeframe=timeframe,
            ohlcv=ohlcv,
            context=context,
            base_stake=base_stake,
            default_leverage=default_leverage,
        )
        assert isinstance(decision, EntryDecision)
        validate_entry_decision(decision)
        decision.inference_latency_ms = round(elapsed_ms, 3)
        if self.confidence_threshold and decision.confidence < self.confidence_threshold:
            # Low confidence is an abstention, not an error.
            decision.action = "DO_NOTHING"
        return decision

    def evaluate_position(
        self,
        *,
        trade_id: str,
        symbol: str,
        ohlcv: Sequence[Sequence[float]],
        position_state: dict[str, Any],
        context: dict[str, Any] | None = None,
        timeframe: str = "15m",
    ) -> PositionDecision:
        model = self._require_model()
        decision, elapsed_ms = self._run(
            model.evaluate_position,
            trade_id=trade_id,
            symbol=symbol,
            ohlcv=ohlcv,
            position_state=position_state,
            context=context,
            timeframe=timeframe,
        )
        assert isinstance(decision, PositionDecision)
        validate_position_decision(decision)
        decision.inference_latency_ms = round(elapsed_ms, 3)
        return decision

    def close(self) -> None:
        self._executor.shutdown(wait=False)


__all__ = ["InferenceEngine", "ModelUnavailable"]
