"""Model service (Spec §4, §10)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from system1.core.exceptions import ModelError
from system1.core.settings import load_settings
from system1.models import ModelRegistryService, System1Model, TraderS1Adapter
from system1.persistence.database import build_database


class ModelService:
    def __init__(self) -> None:
        self.database = build_database()
        self.registry = ModelRegistryService(self.database)

    def list(self) -> list[dict[str, Any]]:
        records = self.registry.list()
        return [
            {
                "name": r.name,
                "version": r.version,
                "feature_version": r.feature_version,
                "status": r.status,
                "metrics": r.metrics,
            }
            for r in records
        ]

    def inspect(self, name: str, version: str) -> dict:
        return self.registry.inspect(name, version)

    def activate(self, name: str, version: str) -> dict:
        record = self.registry.activate(name, version)
        return {
            "name": record.name,
            "version": record.version,
            "status": record.status,
        }

    def deactivate(self, name: str, version: str) -> dict:
        record = self.registry.deactivate(name, version)
        return {"name": record.name, "version": record.version, "status": record.status}

    def rollback(self, name: str, version: str) -> dict:
        record = self.registry.rollback(name, version)
        return {"name": record.name, "version": record.version, "status": record.status}

    def sync(self) -> list[dict]:
        manifests = self.registry.sync()
        return [m.as_dict() for m in manifests]

    def load_active(self) -> System1Model:
        return self.registry.active()

    def evaluate_entry(
        self,
        *,
        symbol: str,
        timeframe: str,
        ohlcv: list[list[float]],
        context: dict[str, Any] | None = None,
        base_stake: float = 100.0,
        default_leverage: float = 1.0,
    ) -> dict:
        model = self.load_active()
        from system1.models.inference import InferenceEngine

        engine = InferenceEngine(model)
        decision = engine.evaluate_entry(
            symbol=symbol,
            timeframe=timeframe,
            ohlcv=ohlcv,
            context=context,
            base_stake=base_stake,
            default_leverage=default_leverage,
        )
        return decision.to_dict()

    def evaluate_position(
        self,
        *,
        trade_id: str,
        symbol: str,
        ohlcv: list[list[float]],
        position_state: dict[str, Any],
        context: dict[str, Any] | None = None,
        timeframe: str = "15m",
    ) -> dict:
        model = self.load_active()
        from system1.models.inference import InferenceEngine

        engine = InferenceEngine(model)
        decision = engine.evaluate_position(
            trade_id=trade_id,
            symbol=symbol,
            ohlcv=ohlcv,
            position_state=position_state,
            context=context,
            timeframe=timeframe,
        )
        return decision.to_dict()


__all__ = ["ModelService"]