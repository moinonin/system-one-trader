"""Sprint 20.1: Freqtrade backtest-result JSON -> ledger sqlite reconstruction.

The calibration corpus pipeline accepts Freqtrade-format sqlite ledgers; this
script reconstructs one from a backtest-result export (zip or json) with an
optional exit-reason filter, so non-sqlite data sources become calibration
inputs without hand-editing.

Contract (per load_sqlite_corpus + FreqtradeLedgerAdapter consumers):
- trades table with the live-schema columns the corpus loader reads
  (id, exchange, pair, strategy, is_open, open/close_rate, close_profit,
  stake_amount, leverage, max_rate, min_rate, stop_loss_pct, exit_reason,
  timeframe as integer minutes, is_short, dates as naive UTC strings);
- orders table keyed by ft_trade_id (entry slippage/fill stats);
- pairlocks table present (may be empty);
- exit-reason filter applied exactly;
- recorded net preserved verbatim: gross - fees + funding == profit_abs must
  reconcile per trade via the Sprint 20 replay identity.
"""
from __future__ import annotations

import json
import sqlite3
import zipfile

import pytest

from scripts.reconstruct_ft_backtest import reconstruct


FIXTURE_TRADES = [
    {
        "pair": "AAA/USDT:USDT",
        "is_open": 0,
        "is_short": 0,
        "leverage": 1.0,
        "amount": 1000.0,
        "open_rate": 1.10,
        "close_rate": 1.12,
        "fee_open": 0.0002,
        "fee_close": 0.0002,
        "funding_fees": 0.05,
        # identity: (1.12-1.10)*1000 - (0.0002*1.10+0.0002*1.12)*1000 + 0.05
        "profit_abs": 19.606,
        "profit_ratio": 0.017,
        "exit_reason": "trailing_stop_loss",
        "open_date": "2021-01-01 00:15:00+00:00",
        "close_date": "2021-01-01 06:45:00+00:00",
        "trade_duration": 390,
        "stake_amount": 1100.0,
        "max_rate": 1.126,
        "min_rate": 1.095,
        "stop_loss_ratio": -0.02,
        "initial_stop_loss_ratio": -0.02,
        "enter_tag": "first_buy",
        "orders": [
            {"ft_order_side": "buy", "ft_is_entry": True, "safe_price": 1.10,
             "amount": 1000.0, "ft_order_tag": "first_buy"},
            {"ft_order_side": "sell", "ft_is_entry": False, "safe_price": 1.12,
             "amount": 1000.0, "ft_order_tag": "trail_stop_loss"},
        ],
    },
    {
        "pair": "BBB/USDT:USDT",
        "is_open": 0,
        "is_short": 1,
        "leverage": 1.0,
        "amount": 500.0,
        "open_rate": 2.00,
        "close_rate": 2.04,
        "fee_open": 0.0002,
        "fee_close": 0.0002,
        "funding_fees": -0.1,
        # identity: (2.00-2.04)*500 - (0.0002*2.00+0.0002*2.04)*500 - 0.1
        "profit_abs": -20.504,
        "profit_ratio": -0.022,
        "exit_reason": "trailing_stop_loss",
        "open_date": "2021-01-02 00:15:00+00:00",
        "close_date": "2021-01-02 04:00:00+00:00",
        "trade_duration": 225,
        "stake_amount": 1000.0,
        "max_rate": 2.05,
        "min_rate": 1.99,
        "stop_loss_ratio": -0.02,
        "initial_stop_loss_ratio": -0.02,
        "enter_tag": "second_buy",
        "orders": [
            {"ft_order_side": "sell", "ft_is_entry": True, "safe_price": 2.00,
             "amount": 500.0, "ft_order_tag": "second_buy"},
            {"ft_order_side": "buy", "ft_is_entry": False, "safe_price": 2.04,
             "amount": 500.0, "ft_order_tag": "trail_stop_loss"},
        ],
    },
    {
        "pair": "CCC/USDT:USDT",
        "is_open": 0,
        "is_short": 0,
        "leverage": 1.0,
        "amount": 10.0,
        "open_rate": 5.0,
        "close_rate": 4.9,
        "fee_open": 0.0002,
        "fee_close": 0.0002,
        "funding_fees": 0.0,
        # identity: (4.9-5.0)*10 - (0.0002*5.0+0.0002*4.9)*10
        "profit_abs": -1.0198,
        "profit_ratio": -0.02,
        "exit_reason": "stop_loss",
        "open_date": "2021-01-03 00:15:00+00:00",
        "close_date": "2021-01-03 02:00:00+00:00",
        "trade_duration": 105,
        "stake_amount": 50.0,
        "max_rate": 5.01,
        "min_rate": 4.9,
        "stop_loss_ratio": -0.02,
        "initial_stop_loss_ratio": -0.02,
        "enter_tag": "first_buy",
        "orders": [
            {"ft_order_side": "buy", "ft_is_entry": True, "safe_price": 5.0,
             "amount": 10.0, "ft_order_tag": "first_buy"},
            {"ft_order_side": "sell", "ft_is_entry": False, "safe_price": 4.9,
             "amount": 10.0, "ft_order_tag": "stop_loss"},
        ],
    },
]


@pytest.fixture()
def result_json(tmp_path):
    payload = {
        "strategy": {"Strategy313rl": {"trades": FIXTURE_TRADES, "timeframe": "15m"}},
        "strategy_comparison": {},
    }
    src = tmp_path / "backtest-result.json"
    src.write_text(json.dumps(payload), encoding="utf-8")
    return src


def test_reconstruct_filters_exit_reason_and_maps_schema(result_json, tmp_path):
    out = tmp_path / "ledger.sqlite"
    n = reconstruct(
        source=result_json,
        out=out,
        exchange="backtest",
        strategy="Strategy313rl",
        exit_reasons=["trailing_stop_loss"],
    )
    assert n == 2
    con = sqlite3.connect(out)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM trades ORDER BY id").fetchall()
    assert [r["pair"] for r in rows] == ["AAA/USDT:USDT", "BBB/USDT:USDT"]
    first = rows[0]
    # corpus-loader required columns, all present and correctly typed
    assert first["strategy"] == "Strategy313rl"
    assert first["exchange"] == "backtest"
    assert int(first["timeframe"]) == 15  # integer minutes, not '15m'
    assert first["is_open"] == 0
    assert first["close_profit"] == pytest.approx(0.017)
    assert first["open_date"] == "2021-01-01 00:15:00.000000"  # naive UTC string
    assert first["stop_loss_pct"] == pytest.approx(0.02)
    # recorded fee costs derived from rates x notional
    assert first["fee_open_cost"] == pytest.approx(0.0002 * 1.10 * 1000.0)
    # orders table feeds the loader's slippage/fill stats
    orders = con.execute(
        "SELECT * FROM orders WHERE ft_trade_id=1 ORDER BY id"
    ).fetchall()
    assert len(orders) == 2
    assert orders[0]["ft_order_side"] == "buy"
    assert float(orders[0]["price"]) == pytest.approx(1.10)
    # pairlocks table exists (loader reads it unconditionally)
    assert con.execute("SELECT COUNT(*) FROM pairlocks").fetchone()[0] == 0
    con.close()


def test_reconstructed_ledger_reconciles_and_loads(result_json, tmp_path):
    """Replay identity + loader compatibility on the reconstructed ledger."""
    out = tmp_path / "ledger.sqlite"
    reconstruct(source=result_json, out=out, exchange="backtest",
                strategy="Strategy313rl", exit_reasons=["trailing_stop_loss"])

    from system1.backtesting.ledgers import FreqtradeLedgerAdapter

    trades = FreqtradeLedgerAdapter(out).load()
    assert len(trades) == 2
    for t in trades:
        direction = 1 if t.side == "long" else -1
        gross = (t.exit_price - t.entry_price) * t.quantity * direction
        replayed = gross - t.fees + t.funding_fees
        assert abs(replayed - t.realized_profit) <= 0.01, t.symbol

    from scripts.build_and_calibrate_s1 import load_sqlite_corpus

    corpus_trades, pairlocks = load_sqlite_corpus(
        [{"exchange": "backtest", "path": out, "strategy": "Strategy313rl"}]
    )
    assert len(corpus_trades) == 2
    assert {t["pair"] for t in corpus_trades} == {"AAA/USDT:USDT", "BBB/USDT:USDT"}
    assert pairlocks == []


def test_reconstruct_accepts_zip(result_json, tmp_path):
    zipped = tmp_path / "backtest-result.zip"
    with zipfile.ZipFile(zipped, "w") as zf:
        zf.write(result_json, arcname="backtest-result.json")
    out = tmp_path / "ledger.sqlite"
    n = reconstruct(source=zipped, out=out, exchange="backtest",
                    strategy="Strategy313rl", exit_reasons=None)
    assert n == 3  # no filter: every trade


def test_fee_override_recomputes_costs_and_net(result_json, tmp_path):
    """--fee 0.0005: fee costs drop 10x and the recorded net is re-derived
    from the SAME path: gross - fees + funding (counterfactual ledger)."""
    out = tmp_path / "ledger_fee5.sqlite"
    reconstruct(source=result_json, out=out, exchange="backtest",
                strategy="Strategy313rl", exit_reasons=["trailing_stop_loss"],
                fee=0.0005)
    con = sqlite3.connect(out)
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM trades WHERE pair='AAA/USDT:USDT'").fetchone()
    con.close()
    assert row["fee_open"] == pytest.approx(0.0005)
    assert row["fee_open_cost"] == pytest.approx(0.0005 * 1.10 * 1000.0)
    assert row["fee_close_cost"] == pytest.approx(0.0005 * 1.12 * 1000.0)
    # gross (1.12-1.10)*1000 = 20; fees = (0.0005*1.10+0.0005*1.12)*1000 = 1.11
    # funding 0.05 -> corrected net = 20 - 1.11 + 0.05 = 18.94
    assert row["close_profit_abs"] == pytest.approx(20.0 - 1.11 + 0.05, abs=1e-9)
    assert row["close_profit"] == pytest.approx(18.94 / 1100.0, abs=1e-9)

    # and the Sprint 20 replay identity still holds on the corrected ledger
    from system1.backtesting.ledgers import FreqtradeLedgerAdapter

    trades = FreqtradeLedgerAdapter(out).load()
    for t in trades:
        direction = 1 if t.side == "long" else -1
        gross = (t.exit_price - t.entry_price) * t.quantity * direction
        assert abs((gross - t.fees + t.funding_fees) - t.realized_profit) <= 0.01
