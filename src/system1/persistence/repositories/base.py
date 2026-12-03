"""Generic repository base."""
from __future__ import annotations

from typing import Generic, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from system1.persistence.models import Base

ModelT = TypeVar("ModelT", bound=Base)


class Repository(Generic[ModelT]):
    model: type[ModelT]

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, instance: ModelT) -> ModelT:
        self.session.add(instance)
        self.session.flush()
        return instance

    def get(self, primary_key: object) -> ModelT | None:
        return self.session.get(self.model, primary_key)

    def list(self, limit: int | None = None) -> list[ModelT]:
        stmt = select(self.model)
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt))

    def delete(self, instance: ModelT) -> None:
        self.session.delete(instance)
