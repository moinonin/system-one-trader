"""CLI-level reporting tests: table default, JSON/CSV modes (Sprint 19).

Spec: docs/reporting.md — `s1 trade list` renders a readable table by default;
`--format json|csv` stay machine-readable; JSON shape is backward compatible.
"""
from __future__ import annotations

import json
from decimal import Decimal

import pytest
from typer.testing import CliRunner

from system1.cli.app import app
from system1.persistence.database import Database
from system1.persistence.repositories.trade_repository import TradeRepository

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(__import__("os").environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def seeded_db(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "reporting.db"
    monkeypatch.setenv("SYSTEM1_DATABASE__URL", f"sqlite:///{db_file}")
    database = Database(f"sqlite:///{db_file}")
    database.create_all()
    with database.session() as session:
        repo = TradeRepository(session)
        open_trade = repo.create(
            trade_id="open-1",
            exchange="bybit",
            symbol="ETC/USDC:USDC",
            side="short",
            entry_price=Decimal("5.283943"),
            quantity=Decimal("144.1234"),
            stake_amount=Decimal("761.54"),
            leverage=Decimal("1"),
            timeframe="15m",
            trading_mode="paper",
        )
        open_trade.stop_loss = Decimal("5.55025")
        open_trade.take_profit = Decimal("4.91143")
        open_trade.unrealized_profit = Decimal("0.28")
        repo.create(
            trade_id="closed-1",
            exchange="bybit",
            symbol="BTC/USDT:USDT",
            side="long",
            entry_price=Decimal("53146.1271"),
            quantity=Decimal("0.001687"),
            stake_amount=Decimal("89.68"),
            leverage=Decimal("1"),
            timeframe="15m",
            trading_mode="paper",
        )
        repo.close(
            "closed-1",
            exit_price=Decimal("52918.61"),
            realized_profit=Decimal("-100.7903"),
            fees=Decimal("0.12"),
            exit_reason="stop_loss_on_exchange",
        )
    yield


def test_trade_list_default_is_table(seeded_db) -> None:
    result = runner.invoke(app, ["trade", "list"])
    assert result.exit_code == 0
    out = result.stdout
    assert not out.lstrip().startswith("{")  # not raw JSON
    assert "Symbol" in out and "Side" in out and "Exit Reason" in out
    assert "ETC/USDC:USDC" in out and "BTC/USDT:USDT" in out
    assert "OPEN" in out and "CLOSED" in out
    assert "SHORT" in out and "LONG" in out
    assert "stop_loss_on_exchange" in out
    # internal ids are not displayed by default (docs/reporting.md §4)
    assert "open-1" not in out and "closed-1" not in out


def test_trade_list_summary_above_table(seeded_db) -> None:
    result = runner.invoke(app, ["trade", "list"])
    assert result.exit_code == 0
    out = result.stdout
    # Summary header: total profit + long/short with open/closed splits
    assert "Total Profit -100.7903" in out
    assert "Long 1 (open 0, closed 1)" in out
    assert "Short 1 (open 1, closed 0)" in out
    assert "Trades 2" in out
    # ...rendered on top, before the table
    assert out.index("Total Profit") < out.index("Symbol")


def test_trade_list_json_backward_compatible(seeded_db) -> None:
    result = runner.invoke(app, ["trade", "list", "--format", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["count"] == 2
    symbols = {t["symbol"] for t in payload["trades"]}
    assert symbols == {"ETC/USDC:USDC", "BTC/USDT:USDT"}
    first = payload["trades"][0]
    for key in ("symbol", "side", "is_open", "entry_price", "quantity",
                "stake_amount", "realized_profit", "fees", "timeframe", "exit_reason"):
        assert key in first


def test_trade_list_csv(seeded_db) -> None:
    result = runner.invoke(app, ["trade", "list", "--format", "csv"])
    assert result.exit_code == 0
    lines = result.stdout.strip().splitlines()
    assert lines[0].startswith("symbol,side,")
    assert any("ETC/USDC:USDC" in line for line in lines[1:])
    assert any("BTC/USDT:USDT" in line for line in lines[1:])


def test_trade_list_empty_state(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_DATABASE__URL", f"sqlite:///{tmp_path / 'empty.db'}")
    Database(f"sqlite:///{tmp_path / 'empty.db'}").create_all()
    result = runner.invoke(app, ["trade", "list"])
    assert result.exit_code == 0
    assert "No records" in result.stdout


def test_trade_decisions_formats(seeded_db) -> None:
    result = runner.invoke(app, ["trade", "decisions", "--symbol", "ETC/USDC:USDC"])
    assert result.exit_code == 0
    assert "No records" in result.stdout  # no decisions seeded: empty state, table mode

    result = runner.invoke(
        app, ["trade", "decisions", "--symbol", "ETC/USDC:USDC", "--json"]
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "decisions" in payload


def test_risk_status_table_and_json(seeded_db) -> None:
    result = runner.invoke(app, ["risk", "status"])
    assert result.exit_code == 0
    assert not result.stdout.lstrip().startswith("{")
    assert "max_open_positions" in result.stdout or "Max Open" in result.stdout

    result = runner.invoke(app, ["risk", "status", "--format", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "limits" in payload


def test_portfolio_performance_table(seeded_db) -> None:
    result = runner.invoke(app, ["portfolio", "performance"])
    assert result.exit_code == 0
    assert "total_trades" in result.stdout or "Total Trades" in result.stdout
    assert "1" in result.stdout  # one closed trade


def test_order_list_empty_table(seeded_db) -> None:
    result = runner.invoke(app, ["order", "list"])
    assert result.exit_code == 0
    assert "No records" in result.stdout
