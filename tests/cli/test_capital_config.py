"""Contract tests for the capital/universe scaling plan (2026-12-03).

The operator plan: paper capital 100,000 USDT, one concurrent position per
configured pair (26 in config/default.yaml), and a per-trade stake ceiling of
capital * 0.99 / max_open_positions.  The risk-engine stake/order caps must
never sit below that ceiling, and ``s1 trade start`` must take its base stake
from ``trading.default_stake`` when ``--stake`` is omitted.
"""
from __future__ import annotations

import os

import pytest

from system1.cli.trade import _resolve_base_stake
from system1.core.settings import load_settings

CAPITAL = 100_000.0
PAIRS = 26
STAKE_CAP = round(CAPITAL * 0.99 / PAIRS, 2)  # 3807.69


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)


def test_resolved_config_matches_capital_plan() -> None:
    settings = load_settings()
    assert settings.paper.starting_balance == pytest.approx(CAPITAL)
    assert len(settings.trading.symbols) == PAIRS
    assert settings.trading.max_open_positions == PAIRS
    assert settings.risk.max_open_positions == PAIRS
    # Per-trade ceiling = capital * 0.99 / pairs.
    assert settings.trading.default_stake == pytest.approx(STAKE_CAP, abs=0.01)
    assert settings.risk.max_stake_per_trade == pytest.approx(STAKE_CAP, abs=0.01)
    # The exposure cap must allow every pair to be open at the ceiling at once;
    # the old 30% default would have silently capped concurrency at ~7 slots.
    assert settings.risk.max_total_exposure_pct == pytest.approx(99.0)
    # Order-size cap must never reject a full-size (or increased) trade.
    assert settings.risk.max_order_size >= CAPITAL


def test_trade_start_stake_falls_back_to_config() -> None:
    settings = load_settings()
    assert _resolve_base_stake(None, settings) == pytest.approx(STAKE_CAP, abs=0.01)
    assert _resolve_base_stake(500.0, settings) == 500.0


def test_stake_cap_never_trips_risk_rejection() -> None:
    """A base stake at the ceiling cannot exceed the per-trade/order caps."""
    settings = load_settings()
    ceiling = float(settings.trading.default_stake)
    assert ceiling <= settings.risk.max_stake_per_trade + 1e-9
    assert ceiling <= settings.risk.max_order_size + 1e-9
