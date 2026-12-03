"""Backtest run and equity snapshot repositories."""
from __future__ import annotations

from decimal import Decimal

from sqlalchemy import select

from system1.persistence.models import BacktestRun, EquitySnapshot, utcnow
from system1.persistence.repositories.base import Repository


class BacktestRepository(Repository[BacktestRun]):
    model = BacktestRun

    def save_run(
        self,
        *,
        run_id: str,
        model_name: str,
        model_version: str,
        symbol: str,
        timeframe: str,
        start: str,
        end: str,
        config: dict,
        metrics: dict,
        status: str = "completed",
    ) -> BacktestRun:
        run = BacktestRun(
            id=run_id,
            model_name=model_name,
            model_version=model_version,
            symbol=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            config=config,
            metrics=metrics,
            status=status,
        )
        return self.add(run)

    def list_runs(self, limit: int | None = None) -> list[BacktestRun]:
        stmt = select(BacktestRun).order_by(BacktestRun.created_at.desc())
        if limit:
            stmt = stmt.limit(limit)
        return list(self.session.scalars(stmt))


class EquityRepository(Repository[EquitySnapshot]):
    model = EquitySnapshot

    def snapshot(
        self,
        *,
        equity: Decimal,
        balance: Decimal,
        exposure: Decimal,
        unrealized_pnl: Decimal = Decimal("0"),
        realized_pnl: Decimal = Decimal("0"),
    ) -> EquitySnapshot:
        record = EquitySnapshot(
            equity=equity,
            balance=balance,
            exposure=exposure,
            unrealized_pnl=unrealized_pnl,
            realized_pnl=realized_pnl,
            timestamp=utcnow(),
        )
        return self.add(record)

    def history(self, limit: int = 100) -> list[EquitySnapshot]:
        stmt = select(EquitySnapshot).order_by(EquitySnapshot.timestamp.desc()).limit(limit)
        return list(self.session.scalars(stmt))

    def latest(self) -> EquitySnapshot | None:
        stmt = select(EquitySnapshot).order_by(EquitySnapshot.timestamp.desc()).limit(1)
        return self.session.scalar(stmt)
