"""Risk service (Spec §5). Persists operator controls across processes."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from system1.core.settings import load_settings
from system1.persistence.database import build_database
from system1.persistence.repositories.candle_repository import CandleRepository
from system1.persistence.repositories.pair_lock_repository import PairLockRepository
from system1.persistence.repositories.trade_repository import TradeRepository
from system1.risk import (
    RiskEngine,
    RiskLimits,
    compute_equity,
    consecutive_losses,
    current_drawdown,
    limits_override_fields,
    load_kill_switch,
    load_limits,
    save_kill_switch,
    save_limits,
)


class RiskService:
    def __init__(self, database=None) -> None:
        self.settings = load_settings()
        self.database = database or build_database()
        self.database.create_all()
        fallback = RiskLimits(**self.settings.risk.model_dump())
        self.limits = load_limits(self.database, fallback)
        self.engine = RiskEngine(self.limits)
        self.kill_switch = load_kill_switch(
            self.database, enabled=self.settings.risk.enable_kill_switch
        )
        if self.kill_switch.state.active:
            self.engine.activate_kill_switch(
                self.kill_switch.state.reason or "persisted operator halt"
            )
        self._paper_balance = Decimal(str(self.settings.paper.starting_balance))

    def _mark_prices(self, trades) -> dict[str, Decimal]:
        marks: dict[str, Decimal] = {}
        exchange = self.settings.exchange.name
        with self.database.session() as session:
            repository = CandleRepository(session)
            for symbol in {t.symbol for t in trades if t.is_open}:
                latest = repository.range(
                    exchange=exchange,
                    symbol=symbol,
                    timeframe="15m",
                    limit=1,
                )
                if latest:
                    marks[symbol] = latest[-1].close
        return marks

    def snapshot(self) -> dict[str, Any]:
        with self.database.session() as session:
            trades = TradeRepository(session).list_trades()
        marks = self._mark_prices(trades)
        equity, exposure, unrealized, realized = compute_equity(
            self._paper_balance, trades, marks
        )
        balance = self._paper_balance + realized
        peak = self._paper_balance
        running = self._paper_balance
        for trade in sorted(
            (t for t in trades if not t.is_open),
            key=lambda t: t.close_date or t.open_date,
        ):
            running += trade.realized_profit or Decimal("0")
            peak = max(peak, running)
        drawdown_pct = float(current_drawdown(balance, peak))
        open_trades = [t for t in trades if t.is_open]
        today = datetime.now(timezone.utc).date()
        daily_pnl = sum(
            (
                t.realized_profit or Decimal("0")
                for t in trades
                if not t.is_open
                and t.close_date is not None
                and (
                    t.close_date.replace(tzinfo=timezone.utc)
                    if t.close_date.tzinfo is None
                    else t.close_date.astimezone(timezone.utc)
                ).date()
                == today
            ),
            Decimal("0"),
        )
        return {
            "balance": balance,
            "equity": equity,
            "exposure": exposure,
            "unrealized_pnl": unrealized,
            "realized_pnl": realized,
            "daily_pnl": daily_pnl,
            "drawdown_pct": drawdown_pct,
            "open_positions": len(open_trades),
            "total_trades": len(trades),
            "consecutive_losses": consecutive_losses(trades),
            "marks": marks,
        }

    def status(self) -> dict[str, Any]:
        snap = self.snapshot()
        overridden = limits_override_fields(self.database)
        return {
            "kill_switch": self.kill_switch.state.__dict__,
            "limits": self.limits.model_dump(mode="json"),
            "limits_source": {
                "overridden_fields": overridden,
                "yaml_defaults": self.settings.risk.model_dump(mode="json"),
                "note": (
                    "Fields listed in overridden_fields come from the persisted "
                    "system_config['risk.limits'] row and win over YAML; every "
                    "other field follows config/default.yaml."
                ),
            },
            "equity": str(snap["equity"]),
            "balance": str(snap["balance"]),
            "exposure": str(snap["exposure"]),
            "unrealized_pnl": str(snap["unrealized_pnl"]),
            "realized_pnl": str(snap["realized_pnl"]),
            "daily_pnl": str(snap["daily_pnl"]),
            "daily_loss_pct": str(
                abs(min(Decimal("0"), snap["daily_pnl"]))
                / snap["balance"]
                * Decimal("100")
                if snap["balance"] > 0
                else Decimal("0")
            ),
            "drawdown_pct": round(snap["drawdown_pct"], 4),
            "open_positions": snap["open_positions"],
            "total_trades": snap["total_trades"],
            "consecutive_losses": snap["consecutive_losses"],
        }

    def reset_overrides(self, fields: list[str] | None = None) -> dict:
        """Release pinned limit fields so they follow ``config/default.yaml`` again.

        Passing ``fields`` releases only those names; passing none releases
        every pinned field.  The persisted row is rewritten with the current
        YAML values so the released knobs immediately take the YAML setting.
        """
        pinned = set(limits_override_fields(self.database))
        released = pinned if fields is None else pinned & set(fields)
        if not released:
            return {
                "status": "no_changes",
                "overridden_fields": sorted(pinned),
            }
        yaml_defaults = RiskLimits(**self.settings.risk.model_dump())
        merged = self.limits.model_dump()
        yaml_dump = yaml_defaults.model_dump()
        for name in released:
            merged[name] = yaml_dump[name]
        self.limits = RiskLimits(**merged)
        remaining = pinned - released
        save_limits(self.database, self.limits, override_fields=remaining)
        self.engine = RiskEngine(self.limits)
        return {
            "status": "reset",
            "released_fields": sorted(released),
            "overridden_fields": sorted(remaining),
            "limits": self.limits.model_dump(mode="json"),
        }

    def configure(self, **kwargs: Any) -> dict:
        allowed = set(RiskLimits.model_fields)
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return {"status": "no_changes", "limits": self.limits.model_dump(mode="json")}
        self.limits = self.limits.model_copy(update=updates)
        self.limits = RiskLimits(**self.limits.model_dump())
        # Only the fields the operator just set are pinned to the database;
        # every other field keeps following ``config/default.yaml``.
        override_fields = set(limits_override_fields(self.database)) | set(updates)
        save_limits(self.database, self.limits, override_fields=override_fields)
        self.engine = RiskEngine(self.limits)
        return {
            "status": "updated",
            "limits": self.limits.model_dump(mode="json"),
            "overridden_fields": sorted(override_fields),
        }

    def halt(self, reason: str) -> dict:
        state = self.kill_switch.activate(reason)
        self.engine.activate_kill_switch(reason)
        return save_kill_switch(self.database, self.kill_switch)

    def resume(self, confirm: bool) -> dict:
        state = self.kill_switch.deactivate(confirm)
        self.engine.deactivate_kill_switch()
        return save_kill_switch(self.database, self.kill_switch)

    # --- Pair locks ------------------------------------------------------
    def lock_pair(
        self, symbol: str, *, reason: str = "", hours: float | None = None
    ) -> dict:
        """Block new entries for ``symbol`` (permanently or for ``hours``)."""
        until: datetime | None = None
        if hours is not None and hours > 0:
            until = datetime.now(timezone.utc) + timedelta(hours=hours)
        with self.database.session() as session:
            record = PairLockRepository(session).lock(
                symbol=symbol, reason=reason, until=until
            )
            payload = {
                "id": record.id,
                "symbol": record.symbol,
                "reason": record.reason,
                "until": record.until.isoformat() if record.until else None,
                "created_at": record.created_at.isoformat() if record.created_at else None,
            }
        return {"status": "locked", "lock": payload}

    def unlock_pair(self, symbol: str | None = None) -> dict:
        """Remove active locks for ``symbol`` (or all symbols when omitted)."""
        with self.database.session() as session:
            cleared = PairLockRepository(session).clear(symbol)
        return {"status": "unlocked", "cleared": cleared, "symbol": symbol}

    def pair_locks(self) -> dict:
        with self.database.session() as session:
            records = PairLockRepository(session).active()
            payload = [
                {
                    "id": record.id,
                    "symbol": record.symbol,
                    "reason": record.reason,
                    "until": record.until.isoformat() if record.until else None,
                    "created_at": record.created_at.isoformat() if record.created_at else None,
                }
                for record in records
            ]
        return {"active_pairlocks": payload, "count": len(payload)}


__all__ = ["RiskService"]
