"""Sprint 20: shared accounting primitives — parity with the live loop.

The replay engine and the trading loop must share ONE accounting module
(docs/SPRINTS.md Sprint 20, deliverable 1). These tests pin the formulas to
the loop's exact semantics (src/system1/trading/loop.py:873-881):
    gross = (exit_price - entry) * qty * direction
    net   = gross - open_fee_share - close_fee
with fill prices slipped adversely and fees charged per leg.
"""
from __future__ import annotations

from decimal import Decimal

from system1.execution.accounting import (
    fill_fee,
    slipped_fill_price,
    trade_net,
)


def test_slipped_fill_price_long_buy_pays_up():
    # long entry is a BUY: fills at mark + slippage
    assert slipped_fill_price(Decimal("100"), side="buy", slippage_bps=Decimal("2")) == Decimal("100.02")


def test_slipped_fill_price_short_sell_receives_down():
    # short entry is a SELL: fills at mark - slippage
    assert slipped_fill_price(Decimal("100"), side="sell", slippage_bps=Decimal("2")) == Decimal("99.98")


def test_fill_fee_is_per_leg():
    assert fill_fee(Decimal("40.1220"), Decimal("94.9029"), Decimal("0.00055")) == (
        Decimal("40.1220") * Decimal("94.9029") * Decimal("0.00055")
    )


def test_trade_net_matches_loop_formula():
    entry = Decimal("40.1220")
    exit_ = Decimal("39.8180")
    qty = Decimal("94.9029")
    open_fee = fill_fee(entry, qty, Decimal("0.00055"))
    close_fee = fill_fee(exit_, qty, Decimal("0.00055"))
    gross = (exit_ - entry) * qty  # long
    assert trade_net(
        entry, exit_, qty, direction=1, open_fee_share=open_fee, close_fee=close_fee
    ) == gross - open_fee - close_fee


def test_trade_net_short_direction():
    entry = Decimal("5.283943")
    exit_ = Decimal("5.3001")
    qty = Decimal("144.1234")
    fees = fill_fee(entry, qty, Decimal("0.00055")) + fill_fee(exit_, qty, Decimal("0.00055"))
    gross = (entry - exit_) * qty  # short: direction -1
    net = trade_net(
        entry, exit_, qty, direction=-1, open_fee_share=fees / 2, close_fee=fees / 2
    )
    assert net == (entry - exit_) * qty - fees


def test_ltc_ledger_example_reconciles():
    """Live trade LTC/USDC:USDC SHORT from the running paper ledger."""
    entry = Decimal("40.1220")
    exit_ = Decimal("39.8180")
    qty = Decimal("94.9029")
    fees = Decimal("4.1726")  # recorded both-legs total
    recorded_net = Decimal("24.6790")
    replayed = (entry - exit_) * qty - fees
    assert abs(replayed - recorded_net) < Decimal("0.01")
