"""Regression tests for the 2026-12-05 deep audit (docs/DEEP_AUDIT.md)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest

from system1.core.events import EventBus
from system1.models.base import System1Model
from system1.models.contracts import EntryDecision, PositionDecision
from system1.monitoring import CalibrationObservation, OnlineCalibrationMonitor
from system1.monitoring.online_calibration import (
    brier_score,
    expected_calibration_error,
)
from system1.persistence.database import Database
from system1.risk import RiskLimits
from system1.risk.exposure import consecutive_losses
from system1.trading.loop import PaperTradingLoop, TradingConfig

SYMBOL = "BTC/USDT:USDT"
SYMBOL2 = "ETH/USDT:USDT"
TF_MS = 900_000


def _candles(*, count: int = 40, start_ts: int = 1_700_000_000_000) -> list[list[float]]:
    out: list[list[float]] = []
    price = 50_000.0
    for i in range(count):
        out.append(
            [
                start_ts + i * TF_MS,
                price * 0.999,
                price * 1.002,
                price * 0.998,
                price,
                100.0,
            ]
        )
    return out


class _DoNothingModel(System1Model):
    name = "stub-do-nothing"
    version = "1.0.0"
    feature_version = "1.0.0"

    def __init__(self) -> None:
        self.entry_calls = 0

    def evaluate_entry(self, *, symbol, timeframe, ohlcv, context=None, base_stake=100.0, default_leverage=1.0):
        self.entry_calls += 1
        return EntryDecision(
            symbol=symbol,
            timeframe=timeframe,
            action="DO_NOTHING",
            confidence=0.30,
            probability_profitable=0.20,
            expected_return=0.0,
            estimated_risk=0.05,
            recommended_stake=0.0,
            recommended_leverage=default_leverage,
            recommended_stop_loss=0.04,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["TEST"],
            action_probabilities={"GO_LONG": 0.15, "GO_SHORT": 0.15, "DO_NOTHING": 0.70},
        )

    def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
        raise AssertionError("position inference must not run for this stub")


class _LongThenExitModel(System1Model):
    name = "stub-long-exit"
    version = "1.0.0"
    feature_version = "1.0.0"

    def evaluate_entry(self, *, symbol, timeframe, ohlcv, context=None, base_stake=100.0, default_leverage=1.0):
        return EntryDecision(
            symbol=symbol,
            timeframe=timeframe,
            action="GO_LONG",
            confidence=0.60,
            probability_profitable=0.60,
            expected_return=0.012,
            estimated_risk=0.04,
            recommended_stake=base_stake,
            recommended_leverage=default_leverage,
            recommended_stop_loss=0.04,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["TEST"],
            action_probabilities={"GO_LONG": 0.60, "GO_SHORT": 0.10, "DO_NOTHING": 0.30},
        )

    def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state, context=None, timeframe="15m"):
        return PositionDecision(
            trade_id=trade_id,
            symbol=symbol,
            timeframe=timeframe,
            action="EXIT",
            confidence=0.95,
            expected_remaining_return=-0.02,
            recommended_stop_loss=0.04,
            recommended_take_profit=0.09,
            model_name=self.name,
            model_version=self.version,
            feature_version=self.feature_version,
            reason_codes=["NEGATIVE_REMAINING_EDGE"],
            action_probabilities={"HOLD": 0.03, "EXIT": 0.95, "REDUCE_POSITION": 0.01, "INCREASE_POSITION": 0.01},
        )


def _loop(tmp_path: Path, model: System1Model, **config_kwargs) -> PaperTradingLoop:
    db = Database(f"sqlite:///{tmp_path / 'audit.db'}")
    db.create_all()
    config_kwargs.setdefault("mode", "paper")
    config_kwargs.setdefault("symbols", [SYMBOL])
    config_kwargs.setdefault("timeframes", ["15m"])
    config_kwargs.setdefault("stake", Decimal("100"))
    config_kwargs.setdefault("leverage", Decimal("1"))
    config_kwargs.setdefault("starting_balance", Decimal("10000"))
    config_kwargs.setdefault("calibration_state_path", str(tmp_path / "calibration.json"))
    config_kwargs.setdefault("calibration_request_path", str(tmp_path / "request.json"))
    return PaperTradingLoop(
        model=model,
        adapter=None,  # type: ignore[arg-type]
        bus=EventBus(),
        config=TradingConfig(**config_kwargs),
        risk_limits=RiskLimits(
            min_confidence=0.0,
            max_open_positions=10,
            max_total_exposure_pct=100.0,
            max_stake_per_trade=10_000.0,
            max_order_size=100_000.0,
            max_exposure_per_pair_pct=100.0,
        ),
        database=db,
    )


# -- consecutive-loss deadlock ------------------------------------------------


def _closed_trade(pnl: float, close_date: datetime):
    return SimpleNamespace(
        is_open=False,
        realized_profit=Decimal(str(pnl)),
        close_date=close_date,
        open_date=close_date - timedelta(minutes=15),
    )


def test_consecutive_losses_legacy_streak_never_resets_without_a_win() -> None:
    now = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
    trades = [
        _closed_trade(-1.0, now - timedelta(hours=6)),
        _closed_trade(-2.0, now - timedelta(hours=4)),
        _closed_trade(-3.0, now - timedelta(hours=2)),
    ]
    # Legacy behaviour: still a streak of 3 even though the last loss is old.
    assert consecutive_losses(trades) == 3


def test_consecutive_losses_cooldown_breaks_the_deadlock() -> None:
    now = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
    trades = [
        _closed_trade(-1.0, now - timedelta(hours=6)),
        _closed_trade(-2.0, now - timedelta(hours=4)),
        _closed_trade(-3.0, now - timedelta(hours=2)),
    ]
    assert consecutive_losses(trades, now=now, cooldown_minutes=60) == 0
    # Inside the cool-down the streak still blocks new entries.
    assert consecutive_losses(trades, now=now, cooldown_minutes=600) == 3


# -- entry evaluation cadence / concentration --------------------------------


def test_entry_inference_runs_once_per_closed_bar(tmp_path: Path) -> None:
    model = _DoNothingModel()
    loop = _loop(tmp_path, model)
    candles = _candles()

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))

    assert model.entry_calls == 1
    assert loop.decisions == 1


def test_entry_bar_cap_limits_correlated_opens(tmp_path: Path) -> None:
    model = _LongThenExitModel()
    loop = _loop(tmp_path, model, symbols=[SYMBOL, SYMBOL2], max_entries_per_bar=1)
    candles = _candles()

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    asyncio.run(loop.process_candles(SYMBOL2, "15m", candles))

    assert loop.opened == 1
    assert loop.decisions == 1


# -- position head serving horizon / exit hysteresis -------------------------


def test_position_head_waits_for_min_elapsed(tmp_path: Path) -> None:
    model = _LongThenExitModel()
    loop = _loop(
        tmp_path,
        model,
        min_hold_minutes=0.0,
        min_position_eval_minutes=60.0,
        position_exit_confirmations=1,
    )
    candles = _candles()

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 1
    # First closed bar after entry is only ~15 minutes old -> below 60.
    next_bar = candles + [[candles[-1][0] + TF_MS, 50_000, 50_010, 49_990, 50_000, 100.0]]
    asyncio.run(loop.process_candles(SYMBOL, "15m", next_bar))

    with loop.database.session() as session:
        from system1.persistence.repositories.trade_repository import TradeRepository

        assert len(TradeRepository(session).get_open(SYMBOL)) == 1
    assert loop.closed == 0


def test_exit_requires_consecutive_confirmations(tmp_path: Path) -> None:
    model = _LongThenExitModel()
    loop = _loop(
        tmp_path,
        model,
        min_hold_minutes=0.0,
        min_position_eval_minutes=0.0,
        position_exit_confirmations=2,
    )
    candles = _candles()

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))
    assert loop.opened == 1

    bar2 = candles + [[candles[-1][0] + TF_MS, 50_000, 50_010, 49_990, 50_000, 100.0]]
    asyncio.run(loop.process_candles(SYMBOL, "15m", bar2))
    assert loop.closed == 0  # one EXIT is not enough

    bar3 = bar2 + [[bar2[-1][0] + TF_MS, 50_000, 50_010, 49_990, 50_000, 100.0]]
    asyncio.run(loop.process_candles(SYMBOL, "15m", bar3))
    assert loop.closed == 1  # second consecutive EXIT closes

    with loop.database.session() as session:
        from system1.persistence.repositories.analytics_repository import EquityRepository

        history = EquityRepository(session).history()
    assert history, "closing a trade must persist an equity snapshot"
    assert loop.calibration_status.n_observations == 1
    assert (tmp_path / "calibration.json").is_file()


# -- online calibration monitor ----------------------------------------------


def test_expected_calibration_error_and_brier() -> None:
    probs = [0.9, 0.9, 0.1, 0.1]
    outcomes = [True, False, True, False]
    assert expected_calibration_error(probs, outcomes) == pytest.approx(0.4)
    assert brier_score(probs, outcomes) == pytest.approx((0.01 + 0.81 + 0.81 + 0.01) / 4)


def test_monitor_flags_directional_bias_and_requests_recalibration() -> None:
    monitor = OnlineCalibrationMonitor(window_size=20, min_samples=10)
    now = 1_700_000_000_000
    status = None
    for i in range(20):
        status = monitor.push(
            CalibrationObservation(
                trade_id=f"t{i}",
                symbol=SYMBOL,
                side="long",
                realized_return=-0.01,
                realized_pnl=-10.0,
                stake=1000.0,
                timestamp_ms=now + i * 60_000,
                predicted_prob_profitable=0.9,
                predicted_expected_return=0.01,
            )
        )
    assert status is not None
    assert status.n_observations == 20
    assert "DIRECTIONAL_BIAS_DRIFT" in status.reasons
    assert status.recalibration_required
    assert status.proposals["directional_logit_bias"] == 0.0

    request = monitor.build_request(now + 20 * 60_000)
    assert request.status.recalibration_required
    assert request.status.expected_calibration_error is not None


def test_monitor_persistence_round_trip(tmp_path: Path) -> None:
    monitor = OnlineCalibrationMonitor(window_size=10, min_samples=4)
    for i in range(6):
        monitor.push(
            CalibrationObservation(
                trade_id=f"t{i}",
                symbol=SYMBOL,
                side="short",
                realized_return=0.01 if i % 2 else -0.005,
                realized_pnl=5.0 if i % 2 else -2.0,
                stake=1000.0,
                timestamp_ms=1_700_000_000_000 + i,
                predicted_prob_profitable=0.55,
                predicted_expected_return=0.002,
            )
        )
    path = monitor.save(tmp_path / "monitor.json")
    restored = OnlineCalibrationMonitor.load(path, window_size=10, min_samples=4)
    assert len(restored.observations) == 6
    assert restored.observations[-1].trade_id == "t5"


def test_live_physics_config_drops_the_stale_directional_prior() -> None:
    from trader_s1 import load_physics_config

    cfg = load_physics_config()
    assert cfg.entry_directional_logit_bias == 0.0


# -- automatic online calibration ---------------------------------------------


def _calibration_obs(i: int, *, predicted: float, won: bool) -> CalibrationObservation:
    return CalibrationObservation(
        trade_id=f"auto-{i}",
        symbol=SYMBOL,
        side="long",
        realized_return=0.01 if won else -0.01,
        realized_pnl=5.0 if won else -5.0,
        stake=500.0,
        timestamp_ms=1_700_000_000_000 + i * 60_000,
        predicted_prob_profitable=predicted,
        predicted_expected_return=0.004,
    )


def test_fit_overlay_shrinks_overconfident_probabilities() -> None:
    from system1.monitoring.auto_calibration import fit_calibration_overlay

    monitor = OnlineCalibrationMonitor(window_size=40, min_samples=12)
    observations = []
    # The model claims 0.90 but only 30% of those trades win.
    for i in range(20):
        obs = _calibration_obs(i, predicted=0.90, won=(i % 10 < 3))
        observations.append(obs)
        status = monitor.push(obs)

    overlay = fit_calibration_overlay(observations, status, now_ms=1_700_100_000_000)

    assert overlay.n_samples == 20
    assert overlay.platt_a < 1.0
    assert overlay.calibrate_probability(0.90) < 0.90
    assert 0.25 <= overlay.stake_multiplier <= 1.0
    assert overlay.entry_prob_floor >= 0.25
    assert overlay.is_active(now_ms=1_700_100_000_001)


def test_fit_overlay_clamps_unreachable_probability_floor() -> None:
    """A floor above the entry head's maximum blocks every trade forever."""
    from system1.monitoring.auto_calibration import fit_calibration_overlay

    monitor = OnlineCalibrationMonitor(window_size=40, min_samples=12)
    observations = []
    # A perfect-but-overconfident window: win_rate 1.0 would pick floor 0.45,
    # but this model's entry head caps probability_profitable at 0.3867.
    for i in range(20):
        obs = _calibration_obs(i, predicted=0.30, won=True)
        observations.append(obs)
        status = monitor.push(obs)

    assert status.recalibration_required

    clamped = fit_calibration_overlay(
        observations,
        status,
        now_ms=1_700_100_000_000,
        entry_prob_ceiling=0.3867,
    )
    unclamped = fit_calibration_overlay(
        observations, status, now_ms=1_700_100_000_000
    )

    assert unclamped.entry_prob_floor == pytest.approx(0.45)
    assert clamped.entry_prob_floor < 0.3867
    assert clamped.entry_prob_floor == pytest.approx(0.3867 * 0.98)


def test_auto_calibrator_waits_for_twelve_trades_and_cools_down(tmp_path: Path) -> None:
    from system1.monitoring.auto_calibration import AutoCalibrator

    monitor = OnlineCalibrationMonitor(window_size=40, min_samples=12)
    calibrator = AutoCalibrator(
        overlay_path=tmp_path / "overlay.json",
        audit_path=tmp_path / "audit.json",
        model_dir=tmp_path / "model",
        rebuild_enabled=False,
        overlay_cooldown_s=60.0,
    )
    # Eleven trades: below the 12-sample floor even though calibration is bad.
    for i in range(11):
        status = monitor.push(
            _calibration_obs(i, predicted=0.90, won=(i % 3 == 0))
        )
    result = calibrator.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=1_700_000_000_000
    )
    assert result.triggered is False

    status = monitor.push(_calibration_obs(11, predicted=0.90, won=False))
    assert status.recalibration_required
    first = calibrator.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=1_700_000_001_000
    )
    assert first.triggered is True
    assert (tmp_path / "overlay.json").is_file()
    assert first.overlay.platt_a < 1.0

    second = calibrator.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=1_700_000_030_000
    )
    assert second.triggered is False  # inside the one-minute cool-down
    assert second.detail == "overlay cool-down"


def test_auto_calibrator_skips_refit_without_new_observations(tmp_path: Path) -> None:
    """A frozen window must never refit — TTL expiry is the deadlock escape."""
    from system1.monitoring.auto_calibration import AutoCalibrator

    def _calibrator() -> AutoCalibrator:
        return AutoCalibrator(
            overlay_path=tmp_path / "overlay.json",
            audit_path=tmp_path / "audit.json",
            model_dir=tmp_path / "model",
            rebuild_enabled=False,
            overlay_cooldown_s=60.0,
        )

    monitor = OnlineCalibrationMonitor(window_size=40, min_samples=12)
    calibrator = _calibrator()
    for i in range(12):
        status = monitor.push(_calibration_obs(i, predicted=0.90, won=False))
    assert status.recalibration_required

    fit_ms = 1_700_000_001_000
    first = calibrator.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=fit_ms
    )
    assert first.triggered is True

    # Two hours later, cool-down long passed, but the window is unchanged
    # (zero trades closed since the fit): the refit must be refused.
    stale = calibrator.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=fit_ms + 7_200_000
    )
    assert stale.triggered is False
    assert stale.detail == "no new observations since last overlay"

    # A restart reloads the audit and must honour the same guard.
    reloaded = _calibrator()
    still_stale = reloaded.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=fit_ms + 7_200_000
    )
    assert still_stale.triggered is False
    assert still_stale.detail == "no new observations since last overlay"

    # One new closed trade re-enables the fit.
    status = monitor.push(_calibration_obs(12, predicted=0.90, won=False))
    assert status.n_observations == 13
    refit = calibrator.maybe_calibrate(
        status=status, observations=monitor.observations, now_ms=fit_ms + 7_200_000
    )
    assert refit.triggered is True


def test_loop_periodic_calibration_check_runs_and_throttles(tmp_path: Path) -> None:
    """The loop must re-run the fit check off the trade-close path, throttled."""
    from system1.monitoring.auto_calibration import (
        AutoCalibrationResult,
        CalibrationOverlay,
    )

    model = _DoNothingModel()
    loop = _loop(tmp_path, model)
    calls: list[dict] = []

    def _spy(**kwargs):
        calls.append(kwargs)
        return AutoCalibrationResult(
            triggered=False, overlay=CalibrationOverlay(), detail="spy"
        )

    loop.auto_calibrator.maybe_calibrate = _spy  # type: ignore[method-assign]

    loop.config.calibration_check_interval_s = 0.0
    loop._maybe_periodic_calibration()
    assert len(calls) == 1
    assert calls[0]["status"] is loop.calibration_status
    # Fresh loop, no closed trades: the monitor reports a clean window.
    assert calls[0]["status"].recalibration_required is False

    loop.config.calibration_check_interval_s = 3_600.0
    loop._maybe_periodic_calibration()
    assert len(calls) == 1  # throttled by the cadence


def test_auto_calibrator_restores_artifact_when_build_fails(tmp_path: Path) -> None:
    from system1.monitoring.auto_calibration import AutoCalibrator

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    artifact = model_dir / "artifact.pkl"
    artifact.write_bytes(b"previous-good-artifact")
    (model_dir / "manifest.json").write_text('{"version": 1}', encoding="utf-8")

    calibrator = AutoCalibrator(
        overlay_path=tmp_path / "overlay.json",
        audit_path=tmp_path / "audit.json",
        model_dir=model_dir,
        build_command=["false"],
        rebuild_enabled=True,
        rebuild_cooldown_s=0.0,
    )
    result = calibrator.run_rebuild(1_700_000_000_000, n_observations=12)

    assert result["status"] == "failed"
    assert result["restored"] is True
    assert artifact.read_bytes() == b"previous-good-artifact"


def test_loop_applies_calibration_overlay_floor(tmp_path: Path) -> None:
    import json

    from system1.monitoring.auto_calibration import CalibrationOverlay

    overlay_path = tmp_path / "overlay.json"
    overlay_path.write_text(
        json.dumps(
            CalibrationOverlay(
                platt_a=1.0,
                platt_b=0.0,
                expected_return_scale=0.5,
                stake_multiplier=0.5,
                entry_prob_floor=0.80,
                fitted_at_ms=1,
                expires_at_ms=9_999_999_999_999,
                n_samples=20,
                reasons=("NEGATIVE_EXPECTANCY",),
            ).to_dict()
        ),
        encoding="utf-8",
    )
    model = _LongThenExitModel()
    loop = _loop(
        tmp_path,
        model,
        auto_calibration_overlay_path=str(overlay_path),
        auto_rebuild_artifact=False,
    )
    candles = _candles()

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", candles))

    # The model said GO_LONG at p=0.60; the overlay's floor blocks it.
    assert loop.opened == 0
    assert loop.decisions == 1


def test_loop_clamps_unreachable_overlay_floor_at_runtime(tmp_path: Path) -> None:
    """An old on-disk overlay above the head cap must not deadlock the loop."""
    import json

    from system1.monitoring.auto_calibration import CalibrationOverlay

    overlay_path = tmp_path / "overlay.json"
    overlay_path.write_text(
        json.dumps(
            CalibrationOverlay(
                platt_a=1.0,
                platt_b=0.0,
                expected_return_scale=1.0,
                stake_multiplier=1.0,
                entry_prob_floor=0.80,
                fitted_at_ms=1,
                expires_at_ms=9_999_999_999_999,
                n_samples=20,
                reasons=("CALIBRATION_ECE_DRIFT",),
            ).to_dict()
        ),
        encoding="utf-8",
    )
    model = _LongThenExitModel()
    model.metadata = {"entry_prof_iso_max": 0.60}  # type: ignore[attr-defined]
    loop = _loop(
        tmp_path,
        model,
        auto_calibration_overlay_path=str(overlay_path),
        auto_rebuild_artifact=False,
    )

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles()))

    # Floor 0.80 is impossible for a head capped at 0.60. The clamp lowers the
    # effective floor to 0.588, so the 0.60 entry is allowed instead of
    # deadlocked.
    assert loop.opened == 1


def test_loop_scales_stake_with_calibration_overlay(tmp_path: Path) -> None:
    import json

    from system1.monitoring.auto_calibration import CalibrationOverlay

    overlay_path = tmp_path / "overlay.json"
    overlay_path.write_text(
        json.dumps(
            CalibrationOverlay(
                platt_a=1.0,
                platt_b=0.0,
                expected_return_scale=1.0,
                stake_multiplier=0.5,
                entry_prob_floor=0.10,
                fitted_at_ms=1,
                expires_at_ms=9_999_999_999_999,
                n_samples=20,
                reasons=("WIN_RATE_DEGRADATION",),
            ).to_dict()
        ),
        encoding="utf-8",
    )
    model = _LongThenExitModel()
    loop = _loop(
        tmp_path,
        model,
        auto_calibration_overlay_path=str(overlay_path),
        auto_rebuild_artifact=False,
    )

    import asyncio

    asyncio.run(loop.process_candles(SYMBOL, "15m", _candles()))

    assert loop.opened == 1
    with loop.database.session() as session:
        from system1.persistence.repositories.trade_repository import TradeRepository

        trade = TradeRepository(session).get_open(SYMBOL)[0]
        assert float(trade.stake_amount) == pytest.approx(50.0)


def test_mixed_naive_and_aware_datetimes_do_not_crash_snapshot_or_exposure(tmp_path: Path) -> None:
    """SQLite returns naive datetimes while utcnow() returns aware ones."""
    from system1.risk.exposure import daily_loss

    naive_dt = datetime(2026, 12, 5, 8, 45, 0)
    aware_dt = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)
    trades = [
        _closed_trade(-10.0, naive_dt),
        _closed_trade(-5.0, aware_dt),
    ]
    assert daily_loss(trades, "2026-12-05") == pytest.approx(15.0)
    assert consecutive_losses(trades, now=aware_dt, cooldown_minutes=600) == 2

    model = _DoNothingModel()
    loop = _loop(tmp_path, model)
    with loop.database.session() as session:
        from system1.persistence.repositories.trade_repository import TradeRepository

        repo = TradeRepository(session)
        t1 = repo.create(
            trade_id="t-naive",
            exchange="bybit",
            symbol=SYMBOL,
            timeframe="15m",
            side="long",
            entry_price=Decimal("100.0"),
            quantity=Decimal("1.0"),
            stake_amount=Decimal("100.0"),
            open_date=naive_dt,
        )
        t1.is_open = False
        t1.close_date = naive_dt
        t1.realized_profit = Decimal("-10.0")
        t2 = repo.create(
            trade_id="t-aware",
            exchange="bybit",
            symbol=SYMBOL2,
            timeframe="15m",
            side="long",
            entry_price=Decimal("100.0"),
            quantity=Decimal("1.0"),
            stake_amount=Decimal("100.0"),
            open_date=aware_dt,
        )
        t2.is_open = False
        t2.close_date = aware_dt
        t2.realized_profit = Decimal("-5.0")
        session.flush()
        snap = loop._account_snapshot(repo, SYMBOL)
        assert float(snap["realized"]) == pytest.approx(-15.0)


