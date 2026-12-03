"""Model registry service: discovery, activation, rollback (Spec §10.3)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from system1.core.exceptions import ModelError
from system1.models.artifacts import ArtifactManifest, discover_artifacts, read_manifest
from system1.models.base import ModelUnavailable, System1Model
from system1.models.trader_s1_adapter import TraderS1Adapter
from system1.persistence.database import Database
from system1.persistence.models import ModelRecord
from system1.persistence.repositories.model_repository import ModelRepository


class ModelRegistryService:
    def __init__(self, database: Database, models_root: str | Path | None = None) -> None:
        self.database = database
        self.models_root = Path(models_root) if models_root else None

    def sync(self) -> list[ArtifactManifest]:
        manifests = discover_artifacts(self.models_root)
        with self.database.session() as session:
            repo = ModelRepository(session)
            for manifest in manifests:
                repo.register(
                    name=manifest.name,
                    version=manifest.version,
                    feature_version=manifest.feature_version,
                    artifact_path=manifest.model_dir,
                    metrics=manifest.metrics,
                )
        return manifests

    def list(self) -> list[ModelRecord]:
        with self.database.session() as session:
            return ModelRepository(session).list_models()

    def inspect(self, name: str, version: str) -> dict[str, Any]:
        record = self._record(name, version)
        payload = {
            "name": record.name,
            "version": record.version,
            "feature_version": record.feature_version,
            "status": record.status,
            "artifact_path": record.artifact_path,
            "metrics": record.metrics,
            "trained_at": record.trained_at.isoformat() if record.trained_at else None,
            "activated_at": record.activated_at.isoformat() if record.activated_at else None,
        }
        try:
            manifest = read_manifest(record.artifact_path)
            payload["manifest"] = manifest.as_dict()
        except (OSError, ValueError) as exc:
            payload["manifest_error"] = str(exc)
        return payload

    def activate(self, name: str, version: str) -> ModelRecord:
        record = self._record(name, version)
        # Loading validates the artifact and its feature version before activation.
        TraderS1Adapter(record.artifact_path).load()
        with self.database.session() as session:
            return ModelRepository(session).activate(name, version)

    def deactivate(self, name: str, version: str) -> ModelRecord:
        with self.database.session() as session:
            return ModelRepository(session).deactivate(name, version)

    def rollback(self, name: str, version: str) -> ModelRecord:
        with self.database.session() as session:
            return ModelRepository(session).rollback(name, version)

    def register(
        self,
        *,
        name: str,
        version: str,
        feature_version: str,
        artifact_path: str,
        metrics: dict | None = None,
    ) -> ModelRecord:
        with self.database.session() as session:
            return ModelRepository(session).register(
                name=name,
                version=version,
                feature_version=feature_version,
                artifact_path=artifact_path,
                metrics=metrics or {},
            )

    def active(self) -> System1Model:
        with self.database.session() as session:
            record = ModelRepository(session).active()
        if record is None:
            raise ModelUnavailable(
                "no System 1 model is activated; run `s1 model activate --model <name> --version <version>`"
            )
        try:
            return TraderS1Adapter(record.artifact_path).load()
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelError(f"active model failed to load: {exc}") from exc

    def active_record(self) -> ModelRecord | None:
        with self.database.session() as session:
            return ModelRepository(session).active()

    def _record(self, name: str, version: str) -> ModelRecord:
        with self.database.session() as session:
            record = ModelRepository(session).find(name, version)
        if record is None:
            raise KeyError(f"model {name}:{version} not found in registry")
        return record


__all__ = ["ModelRegistryService"]
