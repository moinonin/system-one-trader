"""Exposure, equity, and drawdown computations from persisted state."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Sequence

from system1.persistence.models import Trade, utcnow
from system1.persistence.repositories.trade_repository import TradeRepository


def compute_equity(
    balance: Decimal,
    trades: Sequence[Trade],
    mark_prices: dict[str, Decimal] | None = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Return (equity, exposure, unrealized_pnl, realized_pnl)."""
    exposure = Decimal("0")
    unrealized = Decimal("0")
    for trade in trades:
        if not trade.is_open:
            continue
        mark = mark_prices.get(trade.symbol) if mark_prices else None
        qty = trade.quantity
        entry = trade.entry_price
        if mark is not None:
            if trade.side == "long":
                pnl = (mark - entry) * qty
            else:
                pnl = (entry - mark) * qty
            unrealized += pnl
        exposure += entry * qty
    realized = sum(
        (t.realized_profit or Decimal("0")) for t in trades if not t.is_open
    )
    equity = balance + unrealized
    return equity, exposure, unrealized, realized


def daily_loss(trades: Sequence[Trade], since: str) -> Decimal:
    from datetime import datetime, timezone

    start = datetime.fromisoformat(since).replace(tzinfo=timezone.utc)
    loss = Decimal("0")
    for trade in trades:
        if not trade.is_open and trade.close_date and trade.close_date >= start:
            pnl = trade.realized_profit or Decimal("0")
            if pnl < 0:
                loss += abs(pnl)
    return loss


def current_drawdown(equity: Decimal, peak_equity: Decimal) -> Decimal:
    if peak_equity <= 0:
        return Decimal("0")
    return (peak_equity - equity) / peak_equity * Decimal("100")


def consecutive_losses(
    trades: Sequence[Trade],
    *,
    now: datetime | None = None,
    cooldown_minutes: float | None = None,
) -> int:
    """Return the count of consecutive losing trades ending at the latest close.

    ``cooldown_minutes`` makes the streak self-healing.  Without it the streak
    is computed over the *entire* trade history and can only reset on a win,
    which deadlocks a live loop forever once the limit is reached (the streak
    can never reset because every new entry is vetoed).  With a cooldown, a
    streak whose most recent loss is older than ``cooldown_minutes`` is
    considered stale and returns 0, so trading resumes after a cool-down
    window instead of requiring an operator restart.
    """
    closed = [t for t in trades if not t.is_open]
    closed.sort(key=lambda t: t.close_date or t.open_date or utcnow())
    if not closed:
        return 0

    if cooldown_minutes is not None and cooldown_minutes > 0:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        else:
            current = current.astimezone(timezone.utc)
        last_close = closed[-1].close_date or closed[-1].open_date
        if last_close is not None:
            if last_close.tzinfo is None:
                last_close = last_close.replace(tzinfo=timezone.utc)
            else:
                last_close = last_close.astimezone(timezone.utc)
            if current - last_close >= timedelta(minutes=float(cooldown_minutes)):
                return 0

    streak = 0
    for trade in closed:
        if (trade.realized_profit or Decimal("0")) <= 0:
            streak += 1
        else:
            streak = 0
    return streak


def pair_exposure(trades: Sequence[Trade], symbol: str) -> Decimal:
    exposure = Decimal("0")
    for trade in trades:
        if trade.is_open and trade.symbol == symbol:
            exposure += trade.entry_price * trade.quantity
    return exposure


def available_balance(balance: Decimal, exposure: Decimal) -> Decimal:
    return max(Decimal("0"), balance - exposure)


__all__ = [
    "available_balance",
    "compute_equity",
    "consecutive_losses",
    "current_drawdown",
    "daily_loss",
    "pair_exposure",
]