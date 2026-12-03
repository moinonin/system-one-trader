"""Database service."""
from __future__ import annotations

from system1.persistence.database import Database, build_database


class DatabaseService:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or build_database()

    def init(self) -> list[str]:
        self.database.create_all()
        return self.database.table_names()

    def upgrade(self) -> str:
        """Apply the current schema.

        This project does not ship Alembic migrations yet, so the canonical
        schema definition is the single source of truth: create any missing
        tables and return the schema revision identifier.
        """
        self.database.create_all()
        return "head"

    def status(self) -> dict:
        counts = self.database.table_counts()
        return {"tables": counts, "total_rows": sum(counts.values())}


__all__ = ["DatabaseService"]