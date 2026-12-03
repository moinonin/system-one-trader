"""Regression tests for scripts/check_open_profit.py price coverage.

Bybit's v5 bulk ``tickers?category=linear`` response only covers USDT-margined
contracts.  The USDC-margined universe (``X/USDC:USDC`` -> legacy ``XPERP``
ids) must be resolved by symbol-specific queries, and when no live price is
available the script must fall back to the loop's stored ``unrealized_profit``
instead of reporting 0.0 on an open position.
"""
from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_open_profit.py"

spec = importlib.util.spec_from_file_location("check_open_profit", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _install_bybit_responses(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Serve the USDT bulk list for the bulk query and a USDC ticker for
    symbol-specific queries.  Records how many network calls were made."""
    calls = {"bulk": 0, "symbol": 0}

    def fake_urlopen(request, timeout=5.0):
        url = request.full_url
        if "symbol=" in url:
            calls["symbol"] += 1
            body = {"result": {"list": [{"symbol": "ETCPERP", "lastPrice": "5.282"}]}}
        else:
            calls["bulk"] += 1
            body = {"result": {"list": [{"symbol": "BTCUSDT", "lastPrice": "50000"}]}}
        return _FakeResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(check.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_bybit_prices_cover_usdc_margined_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_bybit_responses(monkeypatch)

    _, prices = check._fetch_exchange_prices(
        "bybit", symbols=["ETC/USDC:USDC", "BTC/USDT:USDT"]
    )

    assert calls["bulk"] == 1
    assert calls["symbol"] >= 1
    assert prices["BTCUSDT"] == 50000.0
    # USDC perp resolved under its exchange id...
    assert prices["ETCPERP"] == 5.282
    # ...and the unified trade symbol must find it.
    assert check._lookup_price("bybit", "ETC/USDC:USDC", prices) == pytest.approx(5.282)
    assert check._lookup_price("bybit", "BTC/USDT:USDT", prices) == pytest.approx(50000.0)


def test_unresolved_symbol_falls_back_to_stored_unrealized(tmp_path: Path) -> None:
    """No live price -> use the loop's persisted unrealized PnL, not 0.0."""
    db = tmp_path / "system1.db"
    con = sqlite3.connect(db)
    con.execute(
        """
        CREATE TABLE trades (
            id TEXT, exchange TEXT, symbol TEXT, strategy TEXT, timeframe TEXT,
            side TEXT, is_open INTEGER, entry_price REAL, exit_price REAL,
            quantity REAL, stake_amount REAL, leverage REAL, fees REAL,
            funding_fees REAL, stop_loss REAL, take_profit REAL,
            unrealized_profit REAL, realized_profit REAL, open_date TEXT,
            close_date TEXT, exit_reason TEXT, trading_mode TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO trades VALUES (?, 'bybit', 'ETC/USDC:USDC', NULL, '15m', 'short', 1, "
        "5.283943, NULL, 144.12, 761.54, 1.0, 0.84, 0.0, 5.55025, 4.91143, "
        "0.28, 0.0, '2026-12-03 18:46:03', NULL, NULL, 'paper')",
        ("t1",),
    )
    con.commit()
    con.close()

    snap = check.compute_snapshot(db, offline=True)

    assert snap["open_count"] == 1
    row = snap["trades"][0]
    assert row["pnl_abs"] == pytest.approx(0.28)
    assert snap["unrealized_pnl_abs"] == pytest.approx(0.28)
