"""Sprint 20 CLI: `s1 backtest reconcile` — Tier A acceptance surface."""
from __future__ import annotations

import json
import sqlite3
from decimal import Decimal

import pytest
from typer.testing import CliRunner

from system1.cli.app import app
from system1.persistence.database import Database
from system1.persistence.repositories.trade_repository import TradeRepository

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def ledger_db(tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_file = tmp_path / "ledger.db"
    monkeypatch.setenv("SYSTEM1_DATABASE__URL", f"sqlite:///{db_file}")
    database = Database(f"sqlite:///{db_file}")
    database.create_all()
    with database.session() as session:
        repo = TradeRepository(session)
        for i, (symbol, side, entry, exit_, qty, fees, net) in enumerate(
            [
                ("LTC/USDC:USDC", "short", "40.1220", "39.8180", "94.9029", "4.1726", "24.6790"),
                ("ETC/USDC:USDC", "short", "5.283943", "5.3001", "144.1234", "0.8390", "-3.1618"),
            ],
            start=1,
        ):
            tid = f"recon-{i}"
            trade = repo.create(
                trade_id=tid, exchange="bybit", symbol=symbol, side=side,
                entry_price=Decimal(entry), quantity=Decimal(qty),
                stake_amount=Decimal("761.54"), leverage=Decimal("1"),
                timeframe="15m", trading_mode="paper",
            )
            trade.fees = Decimal(fees) / 2
            repo.close(
                tid,
                exit_price=Decimal(exit_),
                realized_profit=Decimal(net),
                fees=Decimal(fees) / 2,
                exit_reason="model_exit",
            )
    return str(db_file)


def test_reconcile_table_pass(ledger_db) -> None:
    result = runner.invoke(app, ["backtest", "reconcile", "--ledger", ledger_db])
    assert result.exit_code == 0, result.stdout
    assert "PASS" in result.stdout
    assert "LTC/USDC:USDC" in result.stdout
    assert "Trades 2" in result.stdout
    assert result.stdout.index("PASS") < result.stdout.index("Symbol")


def test_reconcile_json_payload(ledger_db) -> None:
    result = runner.invoke(
        app, ["backtest", "reconcile", "--ledger", ledger_db, "--format", "json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["passed"] is True
    assert payload["trade_count"] == 2
    assert abs(float(payload["delta_total"])) <= 0.01
    assert {row["symbol"] for row in payload["rows"]} == {"LTC/USDC:USDC", "ETC/USDC:USDC"}
    for key in ("recorded_total", "replayed_total", "max_abs_delta", "cost_model"):
        assert key in payload


def test_reconcile_csv(ledger_db) -> None:
    result = runner.invoke(
        app, ["backtest", "reconcile", "--ledger", ledger_db, "--format", "csv"]
    )
    assert result.exit_code == 0
    lines = result.stdout.strip().splitlines()
    assert lines[0].startswith("symbol,side,")
    assert any("LTC/USDC:USDC" in line for line in lines[1:])


def test_reconcile_fail_exit_code(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "bad.db"
    monkeypatch.setenv("SYSTEM1_DATABASE__URL", f"sqlite:///{db_file}")
    database = Database(f"sqlite:///{db_file}")
    database.create_all()
    with database.session() as session:
        repo = TradeRepository(session)
        trade = repo.create(
            trade_id="bad-1", exchange="bybit", symbol="BTC/USDT:USDT", side="long",
            entry_price=Decimal("53146.1271"), quantity=Decimal("0.001687"),
            stake_amount=Decimal("89.68"), leverage=Decimal("1"),
            timeframe="15m", trading_mode="paper",
        )
        trade.fees = Decimal("0.0492")
        repo.close(
            "bad-1",
            exit_price=Decimal("52918.61"),
            realized_profit=Decimal("99.99"),  # tampered: does not reconcile
            fees=Decimal("0.0492"),
            exit_reason="model_exit",
        )
    result = runner.invoke(app, ["backtest", "reconcile", "--ledger", str(db_file)])
    assert result.exit_code == 1
    assert "FAIL" in result.stdout


def test_reconcile_missing_ledger(tmp_path) -> None:
    result = runner.invoke(app, ["backtest", "reconcile", "--ledger", str(tmp_path / "nope.db")])
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"


def test_reconcile_freqtrade_ledger(tmp_path) -> None:
    db_file = tmp_path / "tradesv3.sqlite"
    con = sqlite3.connect(db_file)
    con.execute(
        """
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY, pair TEXT, is_open INTEGER, is_short INTEGER,
            amount REAL, open_rate REAL, close_rate REAL, fee_open_cost REAL,
            fee_close_cost REAL, funding_fees REAL, close_profit_abs REAL,
            exit_reason TEXT, open_date TEXT, close_date TEXT, timeframe TEXT
        )
        """
    )
    con.execute(
        """
        INSERT INTO trades (pair, is_open, is_short, amount, open_rate, close_rate,
            fee_open_cost, fee_close_cost, funding_fees, close_profit_abs,
            exit_reason, open_date, close_date, timeframe)
        VALUES ('MOVR/USDT:USDT', 0, 0, 5266.34, 1.1058, 1.0871,
            1.1648, 1.1450, 0.0, -100.7902694,
            'stoploss_on_exchange', '2026-10-28 19:24:00.340583',
            '2026-10-29 02:00:17.403000', '15m')
        """
    )
    con.commit()
    con.close()
    result = runner.invoke(app, ["backtest", "reconcile", "--ledger", str(db_file)])
    assert result.exit_code == 0, result.stdout
    assert "PASS" in result.stdout
    assert "FreqtradeLedgerAdapter" in result.stdout
