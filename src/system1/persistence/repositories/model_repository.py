"""Model registry repository."""
from __future__ import annotations

from sqlalchemy import select

from system1.persistence.models import ModelRecord, utcnow
from system1.persistence.repositories.base import Repository


class ModelRepository(Repository[ModelRecord]):
    model = ModelRecord

    def register(
        self,
        *,
        name: str,
        version: str,
        feature_version: str,
        artifact_path: str,
        metrics: dict | None = None,
        dataset_reference: str | None = None,
        training_period: str | None = None,
        status: str = "inactive",
    ) -> ModelRecord:
        existing = self.session.scalar(
            select(ModelRecord).where(
                ModelRecord.name == name, ModelRecord.version == version
            )
        )
        if existing:
            existing.feature_version = feature_version
            existing.artifact_path = artifact_path
            existing.metrics = metrics or {}
            existing.dataset_reference = dataset_reference
            existing.training_period = training_period
            self.session.flush()
            return existing
        record = ModelRecord(
            name=name,
            version=version,
            feature_version=feature_version,
            artifact_path=artifact_path,
            metrics=metrics or {},
            dataset_reference=dataset_reference,
            training_period=training_period,
            status=status,
        )
        return self.add(record)

    def find(self, name: str, version: str) -> ModelRecord | None:
        return self.session.scalar(
            select(ModelRecord).where(
                ModelRecord.name == name, ModelRecord.version == version
            )
        )

    def active(self) -> ModelRecord | None:
        return self.session.scalar(
            select(ModelRecord).where(ModelRecord.status == "active").limit(1)
        )

    def activate(self, name: str, version: str) -> ModelRecord:
        record = self.find(name, version)
        if record is None:
            raise KeyError(f"model {name}:{version} not found")
        for other in self.session.scalars(
            select(ModelRecord).where(ModelRecord.status == "active")
        ):
            other.status = "inactive"
        record.status = "active"
        record.activated_at = utcnow()
        self.session.flush()
        return record

    def deactivate(self, name: str, version: str) -> ModelRecord:
        record = self.find(name, version)
        if record is None:
            raise KeyError(f"model {name}:{version} not found")
        record.status = "inactive"
        self.session.flush()
        return record

    def rollback(self, name: str, version: str) -> ModelRecord:
        """Deactivate ``version`` and re-activate the most recently trained other version."""
        record = self.find(name, version)
        if record is None:
            raise KeyError(f"model {name}:{version} not found")
        record.status = "rolled_back"
        previous = self.session.scalars(
            select(ModelRecord)
            .where(ModelRecord.name == name, ModelRecord.version != version)
            .order_by(ModelRecord.trained_at.desc())
            .limit(1)
        ).first()
        if previous is None:
            raise ValueError(f"no alternative version to roll back to for {name}")
        previous.status = "active"
        previous.activated_at = utcnow()
        self.session.flush()
        return previous

    def list_models(self, name: str | None = None) -> list[ModelRecord]:
        stmt = select(ModelRecord).order_by(ModelRecord.trained_at.desc())
        if name:
            stmt = stmt.where(ModelRecord.name == name)
        return list(self.session.scalars(stmt))
