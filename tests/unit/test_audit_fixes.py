"""Regression tests for the P0/P1 fixes in FULL_APPLICATION_AUDIT.md."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from system1.backtesting.engine import BacktestConfig, BacktestEngine
from system1.core.events import EventBus
from system1.core.settings import load_settings
from system1.features.builder import FeatureBuilder, context_from_history
from system1.models.artifacts import discover_artifacts
from system1.models.base import System1Model
from system1.models.contracts import EntryDecision, PositionDecision
from system1.persistence.database import Database
from system1.persistence.models import Candle
from system1.persistence.repositories.candle_repository import CandleRepository
from system1.risk import RiskLimits, limits_override_fields, load_limits
from system1.services.risk_service import RiskService
from system1.trading.loop import PaperTradingLoop, TradingConfig

SYMBOL = "BTC/USDT:USDT"


def _candles(close_last: float = 50000.0, count: int = 40) -> list[list[float]]:
    out = []
    px = close_last * 0.99
    for i in range(count):
        c = px + (close_last - px) * (i / (count - 1))
        out.append([1_700_000_000_000 + i * 900_000, c * 0.999, c * 1.002, c * 0.998, c, 100.0])
    return out


class _BaseStub(System1Model):
    name = "stub-s1"
    version = "1.0.0"
    feature_version = "1.0.0"

    def evaluate_entry(self, *, symbol, timeframe, ohlcv, context=None, base_stake=100.0, default_leverage=1.0):
        return EntryDecision(
            symbol=symbol,
            timeframe=timeframe,
            action="GO_LONG",
            confidence=0.58,
            probability_profitable=0.64,
            expected_return=0.012,
            estimated_risk=0.05,
            recommended_stake=base_stake * 0.85,
            recommended_leverage=default_leverage,
            recommended_stop_loss=0.04,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["TEST"],
            action_probabilities={"GO_LONG": 0.58, "GO_SHORT": 0.12, "DO_NOTHING": 0.30},
        )

    def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
        return PositionDecision(
            trade_id=trade_id,
            symbol=symbol,
            timeframe=timeframe,
            action="HOLD",
            confidence=0.7,
            expected_remaining_return=0.01,
            recommended_stop_loss=0.03,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["TEST"],
            action_probabilities={"HOLD": 0.7, "EXIT": 0.1, "REDUCE_POSITION": 0.1, "INCREASE_POSITION": 0.1},
        )


class _ExitStub(_BaseStub):
    def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
        decision = super().evaluate_position(
            trade_id=trade_id,
            symbol=symbol,
            ohlcv=ohlcv,
            position_state=position_state,
            context=context,
            timeframe=timeframe,
        )
        decision.action = "EXIT"
        return decision


def _loop(tmp_path: Path, model: System1Model, *, min_hold_minutes: float) -> PaperTradingLoop:
    db = Database(f"sqlite:///{tmp_path / 'loop.db'}")
    db.create_all()
    return PaperTradingLoop(
        model=model,
        adapter=None,  # type: ignore[arg-type]
        bus=EventBus(),
        config=TradingConfig(
            mode="paper",
            symbols=[SYMBOL],
            timeframes=["15m"],
            stake=Decimal("100"),
            leverage=Decimal("2"),
            exchange="bybit",
            min_hold_minutes=min_hold_minutes,
            # The audit regression tests target the bar cadence, not the
            # trained-horizon gate or exit hysteresis.
            min_position_eval_minutes=0.0,
            position_exit_confirmations=1,
            calibration_state_path=str(tmp_path / "calibration.json"),
            calibration_request_path=str(tmp_path / "calibration_request.json"),
        ),
        risk_limits=RiskLimits(min_confidence=0.4),
        database=db,
    )


def test_point_in_time_excludes_the_forming_bar() -> None:
    builder = FeatureBuilder()
    candles = _candles(count=5)
    tf_ms = 900_000
    decision_ts = int(candles[-1][0]) + tf_ms // 2  # halfway through the last bar
    rows = builder._point_in_time(candles, decision_ts, "15m")
    assert int(rows[-1][0]) == int(candles[-2][0])
    assert all(int(r[0]) + tf_ms <= decision_ts for r in rows)


def test_context_from_history_normalises_naive_datetimes() -> None:
    trades = [
        SimpleNamespace(
            is_open=False,
            side="long",
            realized_profit=Decimal("10"),
            close_date=datetime(2026, 1, 1, 12, 0, 0),  # SQLite-style naive
            open_date=datetime(2026, 1, 1, 10, 0, 0),
        ),
        SimpleNamespace(
            is_open=False,
            side="short",
            realized_profit=Decimal("-4"),
            close_date=datetime(2026, 1, 1, 13, 0, 0),
            open_date=datetime(2026, 1, 1, 11, 0, 0),
        ),
        SimpleNamespace(
            is_open=True,
            side="long",
            realized_profit=Decimal("99"),
            close_date=None,
            open_date=datetime(2026, 1, 1, 14, 0, 0),
        ),
    ]
    context = context_from_history(
        trades, decision_ts=datetime(2026, 1, 1, 18, 0, 0, tzinfo=timezone.utc)
    )
    assert context["prior_global_win_rate"] == 0.5
    assert context["prior_consecutive_losses"] == 1.0
    assert context["prior_avg_slippage_bps"] < 1.0


def test_context_from_history_avoids_zero_long_win_rate_lockin_and_uses_fractional_returns() -> None:
    """Short-only history must not force prior_long_win_rate=0.0 or emit dollar-scale avg profit."""
    short_only = [
        SimpleNamespace(
            is_open=False,
            symbol="BTC/USDT:USDT",
            side="short",
            realized_profit=Decimal("2.0"),
            stake_amount=Decimal("100.0"),
            close_date=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
            open_date=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
        ),
        SimpleNamespace(
            is_open=False,
            symbol="ETH/USDT:USDT",
            side="short",
            realized_profit=Decimal("-1.0"),
            stake_amount=Decimal("100.0"),
            close_date=datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone.utc),
            open_date=datetime(2026, 1, 1, 11, 0, 0, tzinfo=timezone.utc),
        ),
        SimpleNamespace(
            is_open=False,
            symbol="BTC/USDT:USDT",
            side="short",
            realized_profit=Decimal("3.0"),
            stake_amount=Decimal("100.0"),
            close_date=datetime(2026, 1, 1, 14, 0, 0, tzinfo=timezone.utc),
            open_date=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        ),
    ]
    ctx = context_from_history(
        short_only,
        decision_ts=datetime(2026, 1, 1, 18, 0, 0, tzinfo=timezone.utc),
        symbol="BTC/USDT:USDT",
    )
    # 0 closed longs -> falls back to global win rate (2/3), NOT 0.0
    assert ctx["prior_long_win_rate"] == pytest.approx(2.0 / 3.0)
    assert ctx["prior_short_win_rate"] == pytest.approx(2.0 / 3.0)
    # Fractional average return: (+0.02 - 0.01 + 0.03) / 3 = +0.01333..., NOT +1.333 dollars
    assert ctx["prior_avg_profit"] == pytest.approx(0.04 / 3.0)
    # Profit factor clipped to [0.2, 4.0]: gross_win=0.05, gross_loss=0.01 -> 5.0 clipped to 4.0
    assert ctx["prior_profit_factor"] == pytest.approx(4.0)
    # Cumulative fractional drawdown: peak 0.02 -> 0.01 -> dd = 0.01
    assert ctx["prior_recent_drawdown"] == pytest.approx(0.01)


def test_candle_repository_latest_limit_returns_newest_rows(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'candles.db'}")
    db.create_all()
    with db.session() as session:
        for i in range(10):
            session.add(
                Candle(
                    exchange="bybit",
                    symbol=SYMBOL,
                    timeframe="15m",
                    timestamp=1_700_000_000_000 + i * 900_000,
                    open=Decimal(i),
                    high=Decimal(i),
                    low=Decimal(i),
                    close=Decimal(i),
                    volume=Decimal("1"),
                )
            )
    with db.session() as session:
        rows = CandleRepository(session).range(
            exchange="bybit", symbol=SYMBOL, timeframe="15m", limit=3
        )
    assert [int(r.timestamp) for r in rows] == [
        1_700_000_000_000 + 7 * 900_000,
        1_700_000_000_000 + 8 * 900_000,
        1_700_000_000_000 + 9 * 900_000,
    ]


def test_discover_artifacts_disambiguates_duplicate_versions(tmp_path: Path) -> None:
    for name in ("model_a", "model_b"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "model_name": "trader-s1",
                    "model_version": "1.0.0",
                    "feature_version": "1.0.0",
                    "metadata": {"entry_ece_post_cal": 0.03},
                }
            )
        )
    manifests = discover_artifacts(tmp_path)
    versions = [m.version for m in manifests]
    assert len(set(versions)) == 2
    assert "1.0.0" in versions
    assert manifests[0].metrics["entry_ece_post_cal"] == 0.03


def test_kill_switch_persists_across_processes(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'risk.db'}")
    db.create_all()
    first = RiskService(database=db)
    first.halt("operator test")
    # A brand-new service simulates the running loop picking up the halt.
    second = RiskService(database=db)
    assert second.kill_switch.state.active is True
    assert second.engine.kill_switch_active is True
    second.resume(confirm=True)
    assert RiskService(database=db).kill_switch.state.active is False


def test_loop_never_reenters_the_same_closed_candle(tmp_path: Path) -> None:
    loop = _loop(tmp_path, _ExitStub(), min_hold_minutes=0.0)
    candles = _candles()
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 1
    # Position inference is bar-driven: the entry candle is never re-evaluated.
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.closed == 0, "position inference must not run twice on the entry bar"
    # The next closed bar is the first one eligible for Position Head inference.
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert loop.closed == 1
    # The same bar again must not reopen a second trade.
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert loop.opened == 1, "loop must not churn a second trade on the same candle"
    assert loop.skipped_bars >= 1


def test_min_hold_grace_blocks_premature_model_exit(tmp_path: Path) -> None:
    loop = _loop(tmp_path, _ExitStub(), min_hold_minutes=60.0)
    candles = _candles()
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 1
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.closed == 0, "model_exit must respect the minimum hold window"
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert loop.closed == 0, "grace window must still block the model exit"
    assert loop._latest_pos_decisions
    trade_id = next(iter(loop._latest_pos_decisions))
    assert loop._latest_pos_decisions[trade_id]["status"] == "WAIT_GRACE"


def test_position_inference_is_bar_driven_and_not_repeated(tmp_path: Path) -> None:
    """The Position Head must run once per newly closed bar, not once per poll."""
    calls: list[dict[str, Any]] = []

    class _CountingStub(_BaseStub):
        def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
            calls.append({"context": dict(context or {}), "state": dict(position_state)})
            return super().evaluate_position(
                trade_id=trade_id,
                symbol=symbol,
                ohlcv=ohlcv,
                position_state=position_state,
                context=context,
                timeframe=timeframe,
            )

    loop = _loop(tmp_path, _CountingStub(), min_hold_minutes=0.0)
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles()))
    assert len(calls) == 0, "entry bar must not trigger position inference"
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles()))
    assert len(calls) == 0, "same closed bar must not re-trigger position inference"
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert len(calls) == 1, "a newly closed bar triggers exactly one evaluation"
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert len(calls) == 1, "the same bar must not trigger a second evaluation"


def test_position_context_matches_entry_context(tmp_path: Path) -> None:
    """Position inference must receive the same rolling context as entry."""
    entry_contexts: list[dict[str, Any]] = []
    position_contexts: list[dict[str, Any]] = []

    class _ContextStub(_BaseStub):
        def evaluate_entry(self, *, symbol, timeframe, ohlcv, context=None, base_stake=100.0, default_leverage=1.0):
            entry_contexts.append(dict(context or {}))
            return super().evaluate_entry(
                symbol=symbol,
                timeframe=timeframe,
                ohlcv=ohlcv,
                context=context,
                base_stake=base_stake,
                default_leverage=default_leverage,
            )

        def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
            position_contexts.append(dict(context or {}))
            return super().evaluate_position(
                trade_id=trade_id,
                symbol=symbol,
                ohlcv=ohlcv,
                position_state=position_state,
                context=context,
                timeframe=timeframe,
            )

    loop = _loop(tmp_path, _ContextStub(), min_hold_minutes=0.0)
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles()))
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert entry_contexts and position_contexts
    entry_ctx = entry_contexts[-1]
    pos_ctx = position_contexts[-1]
    for key in (
        "prior_avg_slippage_bps",
        "prior_global_win_rate",
        "prior_recent_drawdown",
        "active_pairlocks",
        "timeframe_mins",
    ):
        assert key in pos_ctx, f"position context missing {key}"
        assert pos_ctx[key] == entry_ctx[key], f"position context diverged on {key}"
    assert pos_ctx["prior_avg_slippage_bps"] == pytest.approx(0.133)


def test_inference_timeout_is_wired_from_configuration(tmp_path: Path) -> None:
    loop = _loop(tmp_path, _BaseStub(), min_hold_minutes=0.0)
    loop.config.inference_timeout_ms = 1000
    assert loop.inference.timeout_ms == 1000
    settings = load_settings()
    assert settings.system1.inference_timeout_ms >= 1000


def test_position_state_uses_realized_entry_execution(tmp_path: Path) -> None:
    """Execution features must reflect the actual fill, not a hardcoded value."""
    captured: list[dict[str, Any]] = []

    class _ExecStub(_BaseStub):
        def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
            captured.append(dict(position_state))
            return super().evaluate_position(
                trade_id=trade_id,
                symbol=symbol,
                ohlcv=ohlcv,
                position_state=position_state,
                context=context,
                timeframe=timeframe,
            )

    loop = _loop(tmp_path, _ExecStub(), min_hold_minutes=0.0)
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles()))
    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles(count=41)))
    assert captured, "position inference must have run"
    state = captured[-1]
    assert "entry_slippage_bps" in state
    assert "partial_fill_ratio" in state
    # The paper fill applies the configured 2 bps slippage against the mark.
    assert state["entry_slippage_bps"] == pytest.approx(2.0, abs=0.01)
    assert state["partial_fill_ratio"] == pytest.approx(1.0)
    # The value must be recorded per trade, not recomputed from a constant.
    assert len(loop._trade_entry_execution) == 1
    recorded = next(iter(loop._trade_entry_execution.values()))
    assert recorded["entry_slippage_bps"] == pytest.approx(2.0, abs=0.01)


def test_realized_entry_slippage_matches_calibration_definition(tmp_path: Path) -> None:
    loop = _loop(tmp_path, _BaseStub(), min_hold_minutes=0.0)
    # |fill - reference| / reference * 10_000, exactly as the corpus computes it.
    assert loop._realized_entry_slippage_bps(
        reference_price=Decimal("100"), fill_price=Decimal("100.02")
    ) == pytest.approx(2.0)
    assert loop._realized_entry_slippage_bps(
        reference_price=Decimal("100"), fill_price=Decimal("99.98")
    ) == pytest.approx(2.0)
    # A non-positive reference must not produce a fabricated value.
    assert loop._realized_entry_slippage_bps(
        reference_price=Decimal("0"), fill_price=Decimal("100")
    ) == 0.0


def test_bybit_websocket_maps_timeframes_to_numeric_intervals() -> None:
    from system1.exchange.websocket import BybitWebSocketClient

    assert BybitWebSocketClient._bybit_interval("15m") == "15"
    assert BybitWebSocketClient._bybit_interval("1h") == "60"
    assert BybitWebSocketClient._bybit_interval("1d") == "D"


def test_event_bus_all_lane_subscription_receives_market_events() -> None:
    from system1.core.events import CandleClosed, EventBus

    async def _run() -> None:
        bus = EventBus()
        queue = bus.subscribe("candle_closed", lane=None)
        await bus.publish(CandleClosed(symbol=SYMBOL, timeframe="15m", timestamp=1))
        assert queue.get_nowait().name == "candle_closed"

    asyncio.run(_run())


def test_backtest_service_runs_and_persists(tmp_path: Path, monkeypatch) -> None:
    from system1.services import backtest_service as bs
    from system1.market_data.storage import SqliteCandleStore

    db = Database(f"sqlite:///{tmp_path / 'bt.db'}")
    db.create_all()
    store = SqliteCandleStore(db)
    rows = []
    px = 100.0
    for i in range(160):
        nxt = px * (1.0 + 0.003 * ((i % 8) - 3.5))
        ts = 1_700_000_000_000 + i * 900_000
        rows.append(
            {
                "exchange": "bybit",
                "symbol": SYMBOL,
                "timeframe": "15m",
                "timestamp": ts,
                "open": px,
                "high": max(px, nxt) * 1.001,
                "low": min(px, nxt) * 0.999,
                "close": nxt,
                "volume": 10.0,
            }
        )
        px = nxt
    store.upsert(rows)
    monkeypatch.setattr(bs, "build_store", lambda database: SqliteCandleStore(database))

    service = bs.BacktestService(database=db)
    result = service.run(
        model=_BaseStub(),
        symbol=SYMBOL,
        timeframe="15m",
        start=str(rows[0]["timestamp"]),
        end=str(rows[-1]["timestamp"] + 900_000),
        stake=Decimal("100"),
        leverage=Decimal("2"),
        run_id="run-a",
    )
    assert result["run_id"] == "run-a"
    assert result["metrics"]["total_trades"] >= 0
    assert len(result["equity_curve"]) >= 1

    report = service.report("run-a", "markdown")
    assert "Backtest run-a" in report["report"]
    compare = service.compare("run-a", "run-a")
    assert compare["delta"] == {} or all(v == 0 for v in compare["delta"].values())
    assert "error" in service.report("missing")


def test_bybit_precision_normalises_tick_sizes() -> None:
    from system1.exchange.bybit import _precision_digits

    assert _precision_digits(0.001) == 3
    assert _precision_digits("0.000001") == 6
    assert _precision_digits(1) == 0
    assert _precision_digits(None) is None


def test_order_manager_applies_full_and_partial_fills() -> None:
    from system1.exchange.base import OrderInfo
    from system1.execution.order_manager import OrderManager
    from system1.execution.orders import Order

    class _Adapter:
        name = "stub"

    manager = OrderManager(_Adapter(), EventBus())
    order = Order(
        id="o1",
        client_order_id="c1",
        symbol=SYMBOL,
        side="buy",
        order_type="market",
        amount=Decimal("2"),
        remaining=Decimal("2"),
    )
    order.transition("VALIDATED")
    order.transition("SUBMITTED")
    order.transition("ACKNOWLEDGED")

    partial = OrderInfo(
        id="x1",
        symbol=SYMBOL,
        side="buy",
        order_type="market",
        amount=Decimal("2"),
        filled=Decimal("1"),
        average_price=Decimal("100"),
        status="PARTIALLY_FILLED",
    )
    manager.apply_exchange_state(order, partial)
    assert order.status == "PARTIALLY_FILLED"
    assert order.filled == Decimal("1")

    final = OrderInfo(
        id="x1",
        symbol=SYMBOL,
        side="buy",
        order_type="market",
        amount=Decimal("2"),
        filled=Decimal("2"),
        average_price=Decimal("101"),
        status="FILLED",
    )
    manager.apply_exchange_state(order, final)
    assert order.status == "FILLED"
    assert order.filled == Decimal("2")
    assert order.average_price == Decimal("100.5")


def test_pair_lock_blocks_new_entries_and_persists(tmp_path: Path) -> None:
    from system1.persistence.repositories.pair_lock_repository import PairLockRepository

    db = Database(f"sqlite:///{tmp_path / 'locks.db'}")
    db.create_all()
    service = RiskService(database=db)
    result = service.lock_pair(SYMBOL, reason="audit test", hours=1)
    assert result["status"] == "locked"
    assert service.pair_locks()["count"] == 1

    # A second service (different process) observes the same lock.
    assert RiskService(database=db).pair_locks()["count"] == 1
    with db.session() as session:
        assert PairLockRepository(session).active_count(SYMBOL) == 1

    service.unlock_pair(SYMBOL)
    assert service.pair_locks()["count"] == 0
    with db.session() as session:
        assert PairLockRepository(session).active_count(SYMBOL) == 0


def test_pair_lock_blocks_trading_loop_entry(tmp_path: Path) -> None:
    loop = _loop(tmp_path, _BaseStub(), min_hold_minutes=0.0)
    db = loop.database
    service = RiskService(database=db)
    service.lock_pair(SYMBOL, reason="entry must be blocked")

    candles = _candles()
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 0, "an active pair lock must block new entries"
    signal = loop._latest_signals[(SYMBOL, "15m")]
    assert signal["status"] == "PAIRLOCKED"

    service.unlock_pair(SYMBOL)
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 1, "entry must resume once the lock is cleared"


# --- Confidence-threshold semantics and YAML/DB precedence -----------------


def test_system1_confidence_threshold_is_honoured_by_the_live_loop(
    tmp_path: Path,
) -> None:
    """``system1.confidence_threshold`` must gate model output, not be dead config."""
    db = Database(f"sqlite:///{tmp_path / 'conf.db'}")
    db.create_all()
    loop = PaperTradingLoop(
        model=_BaseStub(),  # confidence 0.58
        adapter=None,  # type: ignore[arg-type]
        bus=EventBus(),
        config=TradingConfig(mode="paper", symbols=[SYMBOL], timeframes=["15m"]),
        risk_limits=RiskLimits(min_confidence=0.0),
        database=db,
        confidence_threshold=0.0,
    )
    candles = _candles()
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 1, "threshold 0.0 must let the 0.58-confidence signal through"

    # A threshold above the model's confidence abstains before the risk engine.
    db2 = Database(f"sqlite:///{tmp_path / 'conf2.db'}")
    db2.create_all()
    strict = PaperTradingLoop(
        model=_BaseStub(),
        adapter=None,  # type: ignore[arg-type]
        bus=EventBus(),
        config=TradingConfig(mode="paper", symbols=[SYMBOL], timeframes=["15m"]),
        risk_limits=RiskLimits(min_confidence=0.0),
        database=db2,
        confidence_threshold=0.9,
    )
    asyncio.run(strict.process_candles(SYMBOL, "15m", candles))
    assert strict.opened == 0
    assert strict._latest_signals[(SYMBOL, "15m")]["action"] == "DO_NOTHING"


def test_live_loop_and_backtest_engine_share_the_same_confidence_gate(
    tmp_path: Path,
) -> None:
    """Both engines must read ``confidence_threshold`` from the same config."""
    from system1.backtesting.engine import BacktestConfig

    settings = load_settings()
    assert settings.system1.confidence_threshold >= 0.0

    # The backtest engine must not silently substitute the risk-engine gate.
    config = BacktestConfig(
        model_name="stub",
        model_version="1.0.0",
        symbol=SYMBOL,
        timeframe="15m",
        start_ms=0,
        end_ms=1,
        stake=Decimal("100"),
        leverage=Decimal("1"),
        risk=RiskLimits(min_confidence=0.99),
        confidence_threshold=0.25,
    )
    engine = BacktestEngine(
        _BaseStub(),
        SimpleNamespace(query=lambda **kwargs: []),
        config=config,
        risk_limits=config.risk,
    )
    assert engine.inference.confidence_threshold == 0.25
    assert engine.inference.confidence_threshold != config.risk.min_confidence


def test_persisted_risk_overrides_only_pin_the_fields_the_operator_set(
    tmp_path: Path,
) -> None:
    """A YAML edit must not be masked by a stale persisted limits row."""
    db = Database(f"sqlite:///{tmp_path / 'prec.db'}")
    db.create_all()
    service = RiskService(database=db)

    # Operator pins exactly one knob.
    service.configure(min_confidence=0.0)
    assert service.limits.min_confidence == 0.0

    yaml_fallback = RiskLimits(min_confidence=0.4, max_leverage=3.0)
    merged = load_limits(db, yaml_fallback)
    assert merged.min_confidence == 0.0, "explicitly configured field must win"
    assert merged.max_leverage == 3.0, "untouched field must keep following YAML"

    # A later YAML change is picked up for fields nobody configured.
    yaml_fallback = RiskLimits(min_confidence=0.4, max_leverage=7.0)
    merged = load_limits(db, yaml_fallback)
    assert merged.max_leverage == 7.0, "YAML must win for fields outside the override set"


def test_risk_status_reports_the_effective_limits_source(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'src.db'}")
    db.create_all()
    service = RiskService(database=db)
    service.configure(min_confidence=0.0)
    status = service.status()
    assert "min_confidence" in status["limits_source"]["overridden_fields"]
    assert status["limits"]["min_confidence"] == 0.0


def test_risk_reset_overrides_releases_fields_back_to_yaml(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'reset.db'}")
    db.create_all()
    service = RiskService(database=db)
    service.configure(min_confidence=0.0)
    assert service.limits.min_confidence == 0.0

    result = service.reset_overrides(["min_confidence"])
    assert result["status"] == "reset"
    assert result["released_fields"] == ["min_confidence"]
    assert result["overridden_fields"] == []
    # Back to the YAML value.
    assert service.limits.min_confidence == load_settings().risk.min_confidence
    assert limits_override_fields(db) == []
