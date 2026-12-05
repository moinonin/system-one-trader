"""Adapter from the calibrated ``trader_s1`` artifact to the platform protocol (Spec §2.1)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from system1.core.exceptions import ModelError
from system1.features.schema import SCHEMA, FeatureSchemaMismatch
from system1.models.base import ModelUnavailable, System1Model
from system1.models.contracts import EntryDecision, PositionDecision


class TraderS1Adapter(System1Model):
    def __init__(self, model_dir: str | Path, *, physics_config_path: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self._model: Any = None
        self._physics_config_path = physics_config_path
        self.name = "system1"
        self.version = "1.0.0"
        self.feature_version = "1.0.0"

    def load(self) -> "TraderS1Adapter":
        if not (self.model_dir / "artifact.pkl").is_file():
            raise ModelUnavailable(
                f"model artifact not found at {self.model_dir / 'artifact.pkl'}"
            )
        try:
            from trader_s1.model import SystemOneTraderModel

            self._model = SystemOneTraderModel.load(
                self.model_dir, physics_config_path=self._physics_config_path
            )
        except Exception as exc:
            raise ModelError(f"failed to load model from {self.model_dir}: {exc}") from exc
        self.feature_version = getattr(self._model, "feature_version", "1.0.0")
        self.version = getattr(self._model, "MODEL_VERSION", None) or "1.0.0"
        try:
            SCHEMA.assert_version(self.feature_version)
        except FeatureSchemaMismatch as exc:
            raise ModelError(str(exc)) from exc
        return self

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def reload(self) -> "TraderS1Adapter":
        """Reload the artifact in place after an automatic recalibration.

        The old model object is only dropped after the new one loads, so a
        corrupt or partial artifact leaves the running trader on the last good
        model instead of raising through the inference path.
        """
        return self.load()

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
        if self._model is None:
            raise ModelUnavailable("model is not loaded")
        raw = self._model.evaluate_entry(
            symbol=symbol,
            timeframe=timeframe,
            ohlcv=ohlcv,
            context=context,
            base_stake=base_stake,
            default_leverage=default_leverage,
        )
        return EntryDecision(
            symbol=raw.symbol,
            timeframe=raw.timeframe,
            action=raw.action,
            confidence=float(raw.confidence),
            probability_profitable=float(raw.probability_profitable),
            expected_return=float(raw.expected_return),
            estimated_risk=float(raw.estimated_risk),
            recommended_stake=float(raw.recommended_stake),
            recommended_leverage=float(raw.recommended_leverage),
            recommended_stop_loss=float(raw.recommended_stop_loss),
            recommended_take_profit=float(raw.recommended_take_profit),
            entry_range_pct=float(getattr(raw, "entry_range_pct", 0.0)),
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=list(raw.reason_codes),
            action_probabilities=dict(raw.action_probabilities),
            inference_latency_ms=float(raw.inference_latency_ms),
            decision_id=raw.decision_id,
            timestamp=raw.timestamp,
        )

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
        if self._model is None:
            raise ModelUnavailable("model is not loaded")
        raw = self._model.evaluate_position(
            trade_id=trade_id,
            symbol=symbol,
            ohlcv=ohlcv,
            position_state=position_state,
            context=context,
        )
        return PositionDecision(
            trade_id=raw.trade_id,
            symbol=raw.symbol,
            timeframe=timeframe,
            action=raw.action,
            confidence=float(raw.confidence),
            expected_remaining_return=float(raw.expected_remaining_return),
            recommended_stop_loss=float(raw.recommended_stop_loss),
            recommended_take_profit=float(raw.recommended_take_profit),
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=list(raw.reason_codes),
            action_probabilities=dict(raw.action_probabilities),
            inference_latency_ms=float(raw.inference_latency_ms),
            decision_id=raw.decision_id,
            timestamp=raw.timestamp,
        )


__all__ = ["TraderS1Adapter"]
