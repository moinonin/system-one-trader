"""Key/value system configuration repository."""
from __future__ import annotations

from sqlalchemy import select

from system1.persistence.models import SystemConfig, utcnow
from system1.persistence.repositories.base import Repository


class ConfigRepository(Repository[SystemConfig]):
    model = SystemConfig

    def get(self, key: str, default: dict | None = None) -> dict | None:  # type: ignore[override]
        record = self.session.get(SystemConfig, key)
        return record.value if record else default

    def set(self, key: str, value: dict) -> SystemConfig:
        record = self.session.get(SystemConfig, key)
        if record is None:
            record = SystemConfig(key=key, value=value)
            self.session.add(record)
        else:
            record.value = value
            record.updated_at = utcnow()
        self.session.flush()
        return record

    def all(self) -> dict[str, dict]:
        return {row.key: row.value for row in self.session.scalars(select(SystemConfig))}
