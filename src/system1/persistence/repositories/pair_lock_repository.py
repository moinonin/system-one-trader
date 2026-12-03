"""Pair-lock repository: pair-level trading restrictions (Spec §11.1)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select

from system1.persistence.models import PairLock, utcnow
from system1.persistence.repositories.base import Repository


class PairLockRepository(Repository[PairLock]):
    model = PairLock

    def lock(
        self,
        *,
        symbol: str,
        reason: str = "",
        until: datetime | None = None,
    ) -> PairLock:
        record = PairLock(symbol=symbol, reason=reason, until=until, created_at=utcnow())
        return self.add(record)

    def active(self, symbol: str | None = None, *, now: datetime | None = None) -> list[PairLock]:
        """Return locks that are still in force at ``now``."""
        moment = now or datetime.now(timezone.utc)
        stmt = select(PairLock)
        if symbol:
            stmt = stmt.where(PairLock.symbol == symbol)
        records = list(self.session.scalars(stmt))
        out: list[PairLock] = []
        for record in records:
            if record.until is None:
                out.append(record)
                continue
            until = record.until
            if until.tzinfo is None:
                until = until.replace(tzinfo=timezone.utc)
            if until >= moment:
                out.append(record)
        return out

    def active_count(self, symbol: str | None = None) -> int:
        return len(self.active(symbol))

    def clear(self, symbol: str | None = None) -> int:
        records = (
            self.active(symbol) if symbol is not None else list(self.session.scalars(select(PairLock)))
        )
        for record in records:
            self.session.delete(record)
        self.session.flush()
        return len(records)


__all__ = ["PairLockRepository"]
