"""Regression tests for executable order CLI commands."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from system1.cli.app import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)
    # Isolate the CLI from the operator's real database.  Without this the
    # order commands wrote test rows into ``data/system1.db`` on every test
    # run, which then showed up as non-zero order counts after
    # ``make clean-db``.
    db_path = tmp_path / "orders-test.db"
    monkeypatch.setenv("SYSTEM1_DATABASE__URL", f"sqlite:///{db_path.as_posix()}")


def test_market_order_submit_executes_and_fills_exactly_once() -> None:
    result = runner.invoke(
        app,
        [
            "order",
            "submit",
            "--symbol",
            "BTC/USDT:USDT",
            "--side",
            "buy",
            "--type",
            "market",
            "--amount",
            "0.01",
            "--price",
            "50000",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "never awaited" not in result.output
    order = json.loads(result.stdout)
    assert order["status"] == "FILLED"
    assert order["amount"] == "0.01"
    assert order["filled"] == "0.01"
    assert float(order["remaining"]) == 0.0
    assert float(order["average_price"]) == 50010.0


def test_unfilled_limit_order_is_acknowledged() -> None:
    result = runner.invoke(
        app,
        [
            "order",
            "submit",
            "--symbol",
            "BTC/USDT:USDT",
            "--side",
            "buy",
            "--type",
            "limit",
            "--amount",
            "0.01",
            "--price",
            "40000",
            "--mark-price",
            "50000",
        ],
    )
    assert result.exit_code == 0, result.output
    order = json.loads(result.stdout)
    assert order["status"] == "ACKNOWLEDGED"
    assert order["filled"] == "0"
    assert order["remaining"] == "0.01"


def test_order_cancel_executes() -> None:
    result = runner.invoke(app, ["order", "cancel", "--order-id", "missing-order"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"cancelled": False}
