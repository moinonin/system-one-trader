"""Tests for PaperTradingLoop trade execution, risk alignment, and periodic telemetry."""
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
from system1.risk import RiskLimits
from system1.trading.loop import PaperTradingLoop, TradingConfig


class _StubModel(System1Model):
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
            estimated_risk=0.050,  # tail MAE > expected_return; TP/SL ratio is 2.25x
            recommended_stake=base_stake * 0.85,
            recommended_leverage=default_leverage,
            recommended_stop_loss=0.04,
            recommended_take_profit=0.09,
            entry_range_pct=0.0042,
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
            action="HOLD",
            confidence=0.71,
            expected_remaining_return=0.018,
            recommended_stop_loss=0.03,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["TREND_REMAINS_VALID"],
            action_probabilities={"HOLD": 0.71, "EXIT": 0.10, "REDUCE_POSITION": 0.09, "INCREASE_POSITION": 0.10},
            inference_latency_ms=1.1,
        )


def _sample_candles(close_last: float = 50000.0, count: int = 40) -> list[list[float]]:
    out = []
    px = close_last * 0.99
    for i in range(count):
        c = px + (close_last - px) * (i / 39.0)
        out.append([1700000000000 + i * 900_000, c * 0.999, c * 1.002, c * 0.998, c, 100.0])
    return out


def _next_bar_candles(close_last: float = 50500.0, count: int = 41) -> list[list[float]]:
    """A fresh 15m series whose last closed bar is newer than the entry bar."""
    out = []
    px = close_last * 0.99
    for i in range(count):
        c = px + (close_last - px) * (i / (count - 1))
        out.append([1700000000000 + i * 900_000, c * 0.999, c * 1.002, c * 0.998, c, 100.0])
    return out


def test_loop_opens_calibrated_signal_and_renders_periodic_report(tmp_path: Path):
    db = Database(f"sqlite:///{tmp_path / 'test.db'}")
    db.create_all()

    loop = PaperTradingLoop(
        model=_StubModel(),
        adapter=None,  # type: ignore[arg-type]
        bus=EventBus(),
        config=TradingConfig(
            mode="paper",
            symbols=["BTC/USDT:USDT"],
            timeframes=["15m"],
            stake=Decimal("100"),
            leverage=Decimal("2"),
            exchange="bybit",
            # Position inference is bar-driven and gated by the grace window;
            # disable the grace so the telemetry test can observe a real
            # Position Head decision on the next closed bar.
            min_hold_minutes=0.0,
            # These tests exercise telemetry, not the trained-horizon gate.
            min_position_eval_minutes=0.0,
            position_exit_confirmations=1,
        ),
        risk_limits=RiskLimits(),
        database=db,
    )

    # Tick 1: calibrated 0.58 confidence + 2.25x TP/SL ratio must pass RiskEngine and open trade
    asyncio.run(loop.process_candles("BTC/USDT:USDT", "15m", _sample_candles(50000.0)))
    assert loop.opened == 1
    assert loop.last_error is None

    # The point-in-time entry range pct must reach the live signal telemetry.
    signal = loop._latest_signals[("BTC/USDT:USDT", "15m")]
    assert signal["entry_range_pct"] == pytest.approx(0.0042)

    # Tick 2: a newly closed 15m bar -> Position Head runs once and reports HOLD
    asyncio.run(loop.process_candles("BTC/USDT:USDT", "15m", _next_bar_candles(50500.0)))
    report = loop.format_periodic_report()

    assert "Open Trades: 1 (Long: 1, Short: 0)" in report
    assert "Total Stake: 85.00 USDT" in report
    assert "Unrealized PnL:" in report
    assert "GO_LONG" in report
    assert "HOLD(0.71)" in report
    assert "SL_DIST" in report
    assert "TP_DIST" in report
