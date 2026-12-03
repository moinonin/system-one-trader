"""System 1 decision repository (every decision is persisted)."""
from __future__ import annotations

from decimal import Decimal

from sqlalchemy import select

from system1.persistence.models import System1Decision
from system1.persistence.repositories.base import Repository


class DecisionRepository(Repository[System1Decision]):
    model = System1Decision

    def save(self, decision: dict) -> System1Decision:
        record = System1Decision(**decision)
        return self.add(record)

    def list_decisions(
        self,
        *,
        symbol: str | None = None,
        limit: int = 20,
        decision_type: str | None = None,
    ) -> list[System1Decision]:
        stmt = select(System1Decision).order_by(System1Decision.timestamp.desc())
        if symbol:
            stmt = stmt.where(System1Decision.symbol == symbol)
        if decision_type:
            stmt = stmt.where(System1Decision.decision_type == decision_type)
        stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt))

    def latest(self, symbol: str, decision_type: str = "entry") -> System1Decision | None:
        stmt = (
            select(System1Decision)
            .where(
                System1Decision.symbol == symbol,
                System1Decision.decision_type == decision_type,
            )
            .order_by(System1Decision.timestamp.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)
