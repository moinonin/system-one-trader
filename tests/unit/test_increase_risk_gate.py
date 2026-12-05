"""The Position Head's INCREASE_POSITION must pass the same RiskEngine gate as entries.

A scale-in does not consume a new position slot (``uses_new_slot=False``), but
every capital limit -- per-trade stake, order size, total exposure, per-pair
exposure -- applies to the increment.  Before this gate existed the increase
path bypassed the risk engine entirely and could push the book past its
exposure cap.
"""
from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import pytest

from system1.core.events import EventBus
from system1.models.base import System1Model
from system1.models.contracts import EntryDecision, PositionDecision
from system1.persistence.database import Database
from system1.risk import RiskEngine, RiskLimits
from system1.trading.loop import PaperTradingLoop, TradingConfig


def _sample_candles(close_last: float = 50000.0, count: int = 40) -> list[list[float]]:
    out = []
    px = close_last * 0.99
    for i in range(count):
        c = px + (close_last - px) * (i / (count - 1))
        out.append([1700000000000 + i * 900_000, c * 0.999, c * 1.002, c * 0.998, c, 100.0])
    return out


class _ScalingStubModel(System1Model):
    """Opens on entry, then always asks to scale the position up."""

    name = "stub-s1"
    version = "1.0.0"
    feature_version = "1.0.0"

    def evaluate_entry(
        self,
        *,
        symbol: str,
        timeframe: str,
        ohlcv: Sequence[Sequence[float]],
        context: dict[str, Any] | None = None,
        base_stake: float = 100.0,
        default_leverage: float = 1.0,
    ) -> EntryDecision:
        return EntryDecision(
            symbol=symbol,
            timeframe=timeframe,
            action="GO_LONG",
            confidence=0.58,
            probability_profitable=0.64,
            expected_return=0.012,
            estimated_risk=0.050,
            recommended_stake=base_stake * 0.85,
            recommended_leverage=default_leverage,
            recommended_stop_loss=0.04,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["POSITIVE_MOMENTUM"],
            action_probabilities={"GO_LONG": 0.58, "GO_SHORT": 0.12, "DO_NOTHING": 0.30},
            inference_latency_ms=1.2,
        )

    def evaluate_position(
        self,
        *,
        trade_id: str,
        symbol: str,
        ohlcv: Sequence[Sequence[float]],
        position_state: dict[str, Any],
        context: dict[str, Any] | None = None,
        timeframe: str = "15m",
    ) -> PositionDecision:
        return PositionDecision(
            trade_id=trade_id,
            symbol=symbol,
            timeframe=timeframe,
            action="INCREASE_POSITION",
            confidence=0.66,
            expected_remaining_return=0.018,
            recommended_stop_loss=0.03,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["TREND_REMAINS_VALID"],
            action_probabilities={"HOLD": 0.10, "EXIT": 0.10, "REDUCE_POSITION": 0.10, "INCREASE_POSITION": 0.70},
            inference_latency_ms=1.1,
        )


def _make_loop(database: Database, risk_limits: RiskLimits) -> PaperTradingLoop:
    return PaperTradingLoop(
        model=_ScalingStubModel(),
        adapter=None,  # type: ignore[arg-type]
        bus=EventBus(),
        config=TradingConfig(
            mode="paper",
            symbols=["BTC/USDT:USDT"],
            timeframes=["15m"],
            stake=Decimal("100"),
            leverage=Decimal("1"),
            exchange="bybit",
            # Disable the grace window so tick 2 runs the Position Head.
            min_hold_minutes=0.0,
            # These tests exercise the bar cadence, not the trained-horizon gate.
            min_position_eval_minutes=0.0,
            position_exit_confirmations=1,
        ),
        risk_limits=risk_limits,
        database=database,
    )


def test_engine_skips_slot_check_for_scale_ins() -> None:
    """A scale-in grows an existing slot; max_open_positions must not block it."""
    engine = RiskEngine(RiskLimits(max_open_positions=1))
    kwargs = dict(
        action="INCREASE_POSITION",
        confidence=0.66,
        expected_return=0.018,
        estimated_risk=0.0,
        stake=50.0,
        leverage=1.0,
        symbol="BTC/USDT:USDT",
        current_exposure=100.0,
        daily_pnl=0.0,
        max_drawdown=0.0,
        consecutive_losses=0,
        pair_exposure=100.0,
        available_balance=9900.0,
        equity=10000.0,
        stop_loss_pct=0.03,
        take_profit_pct=0.09,
    )
    at_cap = dict(kwargs, open_positions=1)
    assert engine.evaluate(**at_cap).approved is False  # default: consumes a slot
    assert "MAX_OPEN_POSITIONS_EXCEEDED" in engine.evaluate(**at_cap).reason_codes
    assert engine.evaluate(**dict(at_cap, uses_new_slot=False)).approved is True


def test_increase_within_limits_grows_position(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'test.db'}")
    db.create_all()
    loop = _make_loop(db, RiskLimits())

    asyncio.run(loop.process_candles("BTC/USDT:USDT", "15m", _sample_candles(50000.0)))
    assert loop.opened == 1

    # 41 candles -> the last closed bar is NEW, so the bar-driven Position Head
    # actually runs on tick 2 (same timestamps would be skipped as WAIT_BAR).
    asyncio.run(loop.process_candles("BTC/USDT:USDT", "15m", _sample_candles(50100.0, count=41)))

    with db.session() as session:
        from system1.persistence.repositories.trade_repository import TradeRepository

        trade = TradeRepository(session).get_open("BTC/USDT:USDT")[0]
        # stake 85 (entry) + 42.5 (50% increase fraction) = 127.50
        assert trade.stake_amount == pytest.approx(Decimal("127.50"))
        assert trade.quantity > 0
    assert loop.last_error is None


def test_increase_beyond_total_exposure_is_risk_rejected(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'test.db'}")
    db.create_all()
    # Equity 10000 -> total exposure cap 1.2% = 120.  Entry notional 85 passes;
    # the +42.5 increment (85 -> 127.5) must be rejected.
    loop = _make_loop(db, RiskLimits(max_total_exposure_pct=1.2))

    asyncio.run(loop.process_candles("BTC/USDT:USDT", "15m", _sample_candles(50000.0)))
    assert loop.opened == 1

    asyncio.run(loop.process_candles("BTC/USDT:USDT", "15m", _sample_candles(50100.0, count=41)))

    with db.session() as session:
        from system1.persistence.repositories.trade_repository import TradeRepository

        trade = TradeRepository(session).get_open("BTC/USDT:USDT")[0]
        assert trade.stake_amount == pytest.approx(Decimal("85"))  # unchanged
        assert trade.is_open
    assert loop.last_error is not None
    assert "risk rejected increase" in loop.last_error
    signal = loop._latest_signals[("BTC/USDT:USDT", "15m")]
    assert "TOTAL_EXPOSURE_EXCEEDS_LIMIT" in signal["status"]
