"""Shared fill/accounting primitives (Sprint 20).

Single source of truth for the exact fill and net-PnL semantics of the live
trading loop (``src/system1/trading/loop.py``), the paper broker, and the
replay engine. ``net = gross - open_fee_share - close_fee`` with adversely
slipped market fills and taker fees charged per leg — identical on both sides
of the reconciliation, so "the backtester mirrors the trader" is structural.
"""
from __future__ import annotations

from decimal import Decimal

__all__ = ["slipped_fill_price", "fill_fee", "trade_net"]

_BPS = Decimal("10000")


def slipped_fill_price(mark_price: Decimal, *, side: str, slippage_bps: Decimal) -> Decimal:
    """Market-fill price: buys pay up, sells receive down (loop parity)."""
    slip = slippage_bps / _BPS
    if side == "buy":
        return mark_price * (Decimal("1") + slip)
    if side == "sell":
        return mark_price * (Decimal("1") - slip)
    raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")


def fill_fee(price: Decimal, quantity: Decimal, taker_fee: Decimal) -> Decimal:
    """Taker fee for one fill leg: price * quantity * taker_fee."""
    return price * quantity * taker_fee


def trade_net(
    entry_price: Decimal,
    exit_price: Decimal,
    quantity: Decimal,
    *,
    direction: Decimal | int,
    open_fee_share: Decimal,
    close_fee: Decimal,
) -> Decimal:
    """Net PnL for a (partial) close: gross minus both fee legs.

    ``direction`` is +1 for long, -1 for short (int or Decimal). ``open_fee_share``
    is the entry fee attributed to the closed slice (full entry fee on a full
    close).
    """
    gross = (exit_price - entry_price) * quantity * direction
    return gross - open_fee_share - close_fee
