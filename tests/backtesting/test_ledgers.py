"""Sprint 20: ledger adapters for replay input.

Adapters read *recorded fills only* — entry/exit prices, quantity, fees,
direction, dates. Whole-hold excursion fields (max_rate/min_rate) are
post-close knowledge and must never be read (point-in-time rule, REBUTTAL.md).
"""
from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from system1.backtesting.ledgers import FreqtradeLedgerAdapter, System1LedgerAdapter
from system1.persistence.database import Database
from system1.persistence.repositories.trade_repository import TradeRepository


@pytest.fixture()
def system1_db(tmp_path):
    db_file = tmp_path / "ledger.db"
    database = Database(f"sqlite:///{db_file}")
    database.create_all()
    with database.session() as session:
        repo = TradeRepository(session)
        open_trade = repo.create(
            trade_id="open-1", exchange="bybit", symbol="ETH/USDC:USDC", side="long",
            entry_price=Decimal("1640.0379"), quantity=Decimal("0.4643"),
            stake_amount=Decimal("761.54"), leverage=Decimal("1"),
            timeframe="15m", trading_mode="paper",
        )
        open_trade.fees = Decimal("0.4188")
        repo.close(
            "closed-1",
            exit_price=Decimal("39.8180"),
            realized_profit=Decimal("24.6790"),
            fees=Decimal("4.1726"),
            exit_reason="model_exit",
        ) if False else None
        closed = repo.create(
            trade_id="closed-1", exchange="bybit", symbol="LTC/USDC:USDC", side="short",
            entry_price=Decimal("40.1220"), quantity=Decimal("94.9029"),
            stake_amount=Decimal("3807.69"), leverage=Decimal("1"),
            timeframe="15m", trading_mode="paper",
        )
        closed.fees = Decimal("2.0942")
        repo.close(
            "closed-1",
            exit_price=Decimal("39.8180"),
            realized_profit=Decimal("24.6790"),
            fees=Decimal("2.0784"),
            exit_reason="model_exit",
        )
    return db_file


@pytest.fixture()
def freqtrade_db(tmp_path):
    db_file = tmp_path / "tradesv3.sqlite"
    con = sqlite3.connect(db_file)
    con.execute(
        """
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY, pair TEXT, is_open INTEGER, is_short INTEGER,
            leverage REAL, amount REAL, open_rate REAL, close_rate REAL,
            fee_open REAL, fee_close REAL, fee_open_cost REAL, fee_close_cost REAL,
            close_profit_abs REAL, funding_fees REAL, exit_reason TEXT,
            open_date TEXT, close_date TEXT, timeframe TEXT, stake_amount REAL
        )
        """
    )
    con.execute(
        """
        INSERT INTO trades (pair, is_open, is_short, leverage, amount, open_rate,
            close_rate, fee_open, fee_close, fee_open_cost, fee_close_cost,
            close_profit_abs, funding_fees, exit_reason, open_date, close_date,
            timeframe, stake_amount)
        VALUES ('MOVR/USDT:USDT', 0, 0, 1.0, 5266.34, 1.1058, 1.0871,
            0.0002, 0.0002, 1.1648, 1.1450, -100.7902694, 0.0,
            'stoploss_on_exchange', '2026-10-28 19:24:00.340583',
            '2026-10-29 02:00:17.403000', '15m', 5830.0)
        """
    )
    con.execute(
        """
        INSERT INTO trades (pair, is_open, is_short, leverage, amount, open_rate,
            close_rate, fee_open, fee_close, fee_open_cost, fee_close_cost,
            close_profit_abs, funding_fees, exit_reason, open_date, close_date,
            timeframe, stake_amount)
        VALUES ('ETH/USDT:USDT', 1, 1, 3.0, 12.5, 1640.0, NULL,
            0.0002, 0.0002, 0.82, NULL, NULL, NULL, NULL,
            '2026-12-03 10:00:00.000000', NULL, '15m', 6833.33)
        """
    )
    con.commit()
    con.close()
    return db_file


def test_system1_adapter_loads_closed_trades(system1_db):
    trades = System1LedgerAdapter(system1_db).load()
    assert len(trades) == 1  # open trades excluded
    t = trades[0]
    assert t.trade_id == "closed-1"
    assert t.symbol == "LTC/USDC:USDC"
    assert t.side == "short"
    assert t.entry_price == Decimal("40.1220")
    assert t.exit_price == Decimal("39.8180")
    assert t.quantity == Decimal("94.9029")
    # fees accumulate open + close legs (TradeRepository.close)
    assert t.fees == Decimal("4.1726")
    assert t.realized_profit == Decimal("24.6790")


def test_freqtrade_adapter_loads_closed_trades(freqtrade_db):
    trades = FreqtradeLedgerAdapter(freqtrade_db).load()
    assert len(trades) == 1
    t = trades[0]
    assert t.trade_id == "1"
    assert t.symbol == "MOVR/USDT:USDT"
    assert t.side == "long"
    assert t.fees == Decimal("1.1648") + Decimal("1.1450")
    assert t.realized_profit == Decimal("-100.7902694")


def test_adapters_open_read_only(system1_db, freqtrade_db):
    # mode=ro URI: writes must fail if attempted
    for adapter_cls, path in ((System1LedgerAdapter, system1_db), (FreqtradeLedgerAdapter, freqtrade_db)):
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM trades")
        con.close()
        assert adapter_cls(path).load()  # still readable
