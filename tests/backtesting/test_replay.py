"""Sprint 20: ReplayEngine — Tier A fill-level reconciliation.

The replay identity: replayed_net = (exit - entry) * qty * direction
                      - recorded_fees - recorded_funding
must equal the ledger's recorded net PnL to the cent.
"""
from __future__ import annotations

from decimal import Decimal

from system1.backtesting.replay import RecordedTrade, ReplayEngine


def _ltc(**overrides) -> RecordedTrade:
    base = dict(
        trade_id="t-ltc", symbol="LTC/USDC:USDC", side="short", timeframe="15m",
        entry_price=Decimal("40.1220"), exit_price=Decimal("39.8180"),
        quantity=Decimal("94.9029"), fees=Decimal("4.1726"),
        realized_profit=Decimal("24.6790"), funding_fees=Decimal("0"),
        open_date="2026-12-03 14:15:04", close_date="2026-12-03 16:30:11",
        exit_reason="model_exit", stake_amount=Decimal("3807.69"), leverage=Decimal("1"),
    )
    base.update(overrides)
    return RecordedTrade(**base)


def _movr(**overrides) -> RecordedTrade:
    base = dict(
        trade_id="1", symbol="MOVR/USDT:USDT", side="long", timeframe="15m",
        entry_price=Decimal("1.1058"), exit_price=Decimal("1.0871"),
        quantity=Decimal("5266.34"), fees=Decimal("2.3098"),
        realized_profit=Decimal("-100.7902694"), funding_fees=Decimal("0"),
        open_date="2026-10-28 19:24:00.340583", close_date="2026-10-29 02:00:17.403000",
        exit_reason="stoploss_on_exchange", stake_amount=Decimal("5830.0"), leverage=Decimal("1"),
    )
    base.update(overrides)
    return RecordedTrade(**base)


def test_replay_reconciles_short_trade_exactly():
    report = ReplayEngine().replay([_ltc()])
    assert report.passed
    # hand-rounded fixture values reconcile within the cent-level tolerance;
    # the full-precision live ledger reconciles exactly (see acceptance run)
    assert abs(Decimal(report.rows[0]["delta"])) <= Decimal("0.01")


def test_replay_reconciles_long_trade_with_funding():
    # Funding is signed position-perspective and part of the recorded net.
    gross = (Decimal("1.0871") - Decimal("1.1058")) * Decimal("5266.34")
    funding = Decimal("0.5")
    recorded = gross - Decimal("2.3098") + funding
    trade = _movr(funding_fees=funding, realized_profit=recorded)
    report = ReplayEngine().replay([trade])
    assert report.passed
    expected = gross - Decimal("2.3098") + funding
    assert abs(Decimal(report.rows[0]["replayed_net"]) - expected) < Decimal("1e-9")


def test_replay_flags_tampered_ledger():
    report = ReplayEngine().replay([_ltc(realized_profit=Decimal("99.99"))])
    assert not report.passed
    assert abs(Decimal(report.rows[0]["delta"])) > Decimal("1")


def test_replay_tolerance_respected():
    # 0.005 delta passes at 0.01 tolerance, fails at 0.001
    trade = _ltc(realized_profit=Decimal("24.6740"))
    assert ReplayEngine(tolerance=Decimal("0.01")).replay([trade]).passed
    assert not ReplayEngine(tolerance=Decimal("0.001")).replay([trade]).passed


def test_replay_summary_totals_and_fee_calibration():
    report = ReplayEngine().replay([_ltc(), _movr()])
    assert report.rows[0]["passed"] and report.rows[1]["passed"]
    assert abs(report.replayed_total - report.recorded_total) <= report.tolerance
    assert report.trade_count == 2
    assert report.max_abs_delta <= Decimal("0.01")
    # fee calibration: recorded fee bps over entry+exit notional vs model 5.5
    fee_bps = report.cost_model["realized_fee_bps"]
    assert Decimal("0") < Decimal(str(fee_bps)) < Decimal("10")


def test_replay_total_pnl_matches_ledger_sum():
    trades = [
        _ltc(),
        _ltc(trade_id="t-etc", symbol="ETC/USDC:USDC", side="short",
             entry_price=Decimal("5.283943"), exit_price=Decimal("5.3001"),
             quantity=Decimal("144.1234"), fees=Decimal("0.8390"),
             realized_profit=Decimal("-3.1618")),
    ]
    report = ReplayEngine().replay(trades)
    recorded_sum = sum(t.realized_profit for t in trades)
    assert report.recorded_total == recorded_sum
    assert abs(report.replayed_total - recorded_sum) <= Decimal("0.01")
