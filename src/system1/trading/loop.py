"""Persistent paper-trading loop driven by exchange candles (Spec §21 Phase 6)."""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import select

from system1.core.events import (
    DecisionGenerated,
    EventBus,
    PositionClosed,
    PositionOpened,
)
from system1.core.logging import get_logger
from system1.exchange.base import ExchangeAdapter
from system1.execution.accounting import fill_fee, slipped_fill_price, trade_net
from system1.features.builder import (
    _TRAINING_DEFAULT_SLIPPAGE_BPS,
    context_from_history,
)
from system1.market_data.timeframes import timeframe_to_ms
from system1.models.base import System1Model
from system1.models.contracts import PositionDecision
from system1.models.inference import InferenceEngine
from system1.monitoring import (
    AutoCalibrator,
    CalibrationObservation,
    CalibrationOverlay,
    OnlineCalibrationMonitor,
    clamp_entry_prob_floor,
    load_overlay,
)
from system1.persistence.database import Database, build_database
from system1.persistence.models import System1Decision, TradeEvent
from system1.persistence.repositories.analytics_repository import EquityRepository
from system1.persistence.repositories.config_repository import ConfigRepository
from system1.persistence.repositories.decision_repository import DecisionRepository
from system1.persistence.repositories.order_repository import OrderRepository
from system1.persistence.repositories.pair_lock_repository import PairLockRepository
from system1.persistence.repositories.trade_repository import TradeRepository
from system1.risk import (
    RiskEngine,
    RiskLimits,
    consecutive_losses,
    current_drawdown,
    load_kill_switch,
    load_limits,
    pair_exposure,
)

logger = get_logger("system1.trading.loop")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utc_dt(dt: datetime | None) -> datetime:
    """Normalize SQLite naive datetimes and aware datetimes to UTC."""
    if dt is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def _timeframe_to_minutes(timeframe: str) -> float:
    tf = (timeframe or "15m").strip().lower()
    if tf.endswith("m") and tf[:-1].isdigit():
        return float(int(tf[:-1]))
    if tf.endswith("h") and tf[:-1].isdigit():
        return float(int(tf[:-1]) * 60)
    if tf.endswith("d") and tf[:-1].isdigit():
        return float(int(tf[:-1]) * 1440)
    return 15.0


def _entry_probability_ceiling(model: System1Model) -> float | None:
    """Highest ``probability_profitable`` the loaded entry head can emit.

    The artifact records this as ``entry_prof_iso_max`` in its metadata.  The
    calibration overlay uses it to keep its probability floor attainable; a
    floor above this value would silently block every entry.
    """
    for candidate in (model, getattr(model, "_model", None)):
        metadata = getattr(candidate, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        value = metadata.get("entry_prof_iso_max")
        try:
            ceiling = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if 0.0 < ceiling <= 1.0:
            return ceiling
    return None


def _age_str(open_date: datetime) -> str:
    dt = _utc_dt(open_date)
    mins = max(0, int((_utcnow() - dt).total_seconds() // 60))
    if mins < 60:
        return f"{mins}m"
    return f"{mins // 60}h{mins % 60:02d}m"


@dataclass
class TradingConfig:
    mode: str = "paper"
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT:USDT"])
    timeframes: list[str] = field(default_factory=lambda: ["15m"])
    stake: Decimal = Decimal("100")
    leverage: Decimal = Decimal("1")
    exchange: str = "bybit"
    starting_balance: Decimal = Decimal("10000")
    taker_fee: Decimal = Decimal("0.00055")
    slippage_bps: Decimal = Decimal("2")
    poll_interval_seconds: float = 5.0
    report_interval_seconds: float = 30.0
    candle_limit: int = 120
    # Live inference uses the configured budget; 100 ms was too tight for the
    # multi-symbol loop and caused skipped evaluations under CPU contention.
    inference_timeout_ms: int = 1000
    # Grace period before the Position Head can close/reduce a fresh position.
    min_hold_minutes: float = 15.0
    # The archived Position Head was trained only on 35% / 70% checkpoints
    # (mean elapsed ~733 min), so it had to be silenced before 60 minutes.
    # The 2026-12-05 recalibration added checkpoints on the first 3 closed
    # bars, so the current artifact is in-distribution from the first bar.
    # Keep this at 15 (one bar); if you restore the archived artifact from
    # data/archives/models/, raise it back to 60.
    min_position_eval_minutes: float = 15.0
    # Require N consecutive bar-level EXIT decisions before closing. A single
    # OOD EXIT cannot churn a fresh position.
    position_exit_confirmations: int = 2
    # Portfolio concentration guard: cap how many symbols may open on the same
    # closed bar for one timeframe. Without it every pair can enter in the same
    # second (nine correlated longs opened within eight seconds at 01:00 on
    # 2026-12-05, all losing).
    max_entries_per_bar: int = 3
    # Online calibration / GRG early-warning persistence.
    calibration_state_path: str = "data/calibration/online_calibration.json"
    calibration_request_path: str = "data/calibration/recalibration_request.json"
    # Automatic recalibration: fit a live calibration overlay from closed-trade
    # outcomes, and optionally rebuild the deployed artifact.  The overlay is
    # the self-healing part (it uses the live outcomes); the artifact rebuild
    # is opt-in because it trains on the recorded corpus, not the live stream.
    auto_calibration_enabled: bool = True
    auto_calibration_overlay_path: str = "data/calibration/active_overlay.json"
    auto_calibration_audit_path: str = "data/calibration/auto_calibration.json"
    auto_calibration_overlay_ttl_s: float = 86_400.0
    auto_calibration_cooldown_s: float = 3_600.0
    # Calibration self-check cadence.  Historically the overlay was refitted
    # only inside the trade-close path, so with zero open trades a flagged
    # drift window could never re-run the fit check and a missed refit (loop
    # restart, swallowed exception) was never caught up.  The loop now re-runs
    # the check on this timer too; the calibrator itself still refuses to fit
    # without NEW closed-trade observations, so a frozen window cannot re-arm
    # a blocking overlay past its TTL (TTL expiry stays the escape hatch).
    calibration_check_interval_s: float = 900.0
    auto_rebuild_artifact: bool = False
    auto_rebuild_cooldown_s: float = 21_600.0
    auto_rebuild_min_new_observations: int = 6
    auto_rebuild_timeout_s: float = 1_800.0
    auto_rebuild_model_dir: str = "models/trader_s1_15m"
    auto_rebuild_command: tuple[str, ...] = field(default_factory=tuple)
    reduce_fraction: Decimal = Decimal("0.5")
    increase_fraction: Decimal = Decimal("0.5")


class PaperTradingLoop:
    """Run model inference against fresh candles and persist every state change."""

    def __init__(
        self,
        *,
        model: System1Model,
        adapter: ExchangeAdapter,
        bus: EventBus,
        config: TradingConfig,
        risk_limits: RiskLimits | None = None,
        database: Database | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        if config.mode not in {"paper", "live"}:
            raise ValueError("Trading loop mode must be 'paper' or 'live'")
        if config.mode == "live" and adapter is None:
            raise ValueError("live trading requires a connected exchange adapter")
        self.config = config
        self.bus = bus
        self.adapter = adapter
        self.database = database or build_database()
        self.database.create_all()
        self.risk_limits = load_limits(self.database, risk_limits or RiskLimits())
        self.risk_engine = RiskEngine(self.risk_limits)
        self.kill_switch = load_kill_switch(self.database)
        if self.kill_switch.state.active:
            self.risk_engine.activate_kill_switch(
                self.kill_switch.state.reason or "persisted operator halt"
            )
        # ``system1.confidence_threshold`` is the model-level confidence gate:
        # a decision below it is an abstention (``DO_NOTHING``).  It is applied
        # identically by the backtest engine so both paths agree.
        self.confidence_threshold = float(confidence_threshold or 0.0)
        self.inference = InferenceEngine(
            model,
            timeout_ms=self.config.inference_timeout_ms,
            confidence_threshold=self.confidence_threshold,
        )
        self._running = False
        self._task: asyncio.Task | None = None
        self.started_at: str | None = None
        self.last_heartbeat: str | None = None
        self.last_error: str | None = None
        self.decisions = 0
        self.opened = 0
        self.closed = 0
        self.reduced = 0
        self.skipped_bars = 0
        self.errors = 0
        self.iterations = 0
        self._last_report_ts: float = 0.0
        self._latest_marks: dict[str, Decimal] = {}
        self._latest_signals: dict[tuple[str, str], dict[str, Any]] = {}
        self._latest_pos_decisions: dict[str, dict[str, Any]] = {}
        self._trade_extrema: dict[str, tuple[float, float]] = {}
        self._last_traded_candle: dict[tuple[str, str], int] = {}
        # Entry inference is bar-driven too.  Evaluating on every 5s poll wrote
        # >200k duplicate decisions in 1.5 days and re-ran the model on an
        # unchanged closed bar.
        self._last_evaluated_candle: dict[tuple[str, str], int] = {}
        # Per (timeframe, closed-bar) entry count for the concentration guard.
        self._entries_this_bar: dict[tuple[str, int], int] = {}
        # Consecutive bar-level EXIT decisions per trade (exit hysteresis).
        self._exit_streak: dict[str, int] = {}
        # Online calibration monitor (GRG early warning over realised trades).
        self.calibration_monitor = OnlineCalibrationMonitor.load(
            self.config.calibration_state_path
        )
        self.calibration_status = self.calibration_monitor.evaluate()
        # Live calibration overlay: a Platt map plus conservative sizing fitted
        # to closed-trade outcomes.  It survives restarts and expires on its
        # own so a bad window cannot lock entries out forever.
        self.entry_prob_ceiling = _entry_probability_ceiling(model)
        self.calibration_overlay: CalibrationOverlay = (
            load_overlay(self.config.auto_calibration_overlay_path)
            if self.config.auto_calibration_enabled
            else CalibrationOverlay()
        )
        if self.calibration_overlay.is_active() and self.entry_prob_ceiling is not None:
            # Repair an already-persisted floor that is unreachable for this
            # head (the 2026-12-06 0.45-vs-0.3867 deadlock) so a restart takes
            # effect immediately instead of waiting for the overlay to expire.
            self.calibration_overlay = replace(
                self.calibration_overlay,
                entry_prob_floor=clamp_entry_prob_floor(
                    self.calibration_overlay.entry_prob_floor,
                    self.entry_prob_ceiling,
                ),
            )
        model_dir = getattr(model, "model_dir", None) or self.config.auto_rebuild_model_dir
        self.auto_calibrator = AutoCalibrator(
            overlay_path=self.config.auto_calibration_overlay_path,
            audit_path=self.config.auto_calibration_audit_path,
            model_dir=model_dir,
            build_command=list(self.config.auto_rebuild_command) or None,
            rebuild_enabled=self.config.auto_rebuild_artifact,
            overlay_ttl_s=self.config.auto_calibration_overlay_ttl_s,
            overlay_cooldown_s=self.config.auto_calibration_cooldown_s,
            rebuild_cooldown_s=self.config.auto_rebuild_cooldown_s,
            rebuild_min_new_observations=self.config.auto_rebuild_min_new_observations,
            rebuild_timeout_s=self.config.auto_rebuild_timeout_s,
            entry_prob_ceiling=self.entry_prob_ceiling,
        )
        self.last_auto_calibration: dict[str, Any] | None = None
        self._last_calibration_check_mono: float = 0.0
        self._calibration_tasks: set[asyncio.Task] = set()
        # Bars on which a position was closed.  A close and a fresh entry on
        # the same closed bar would churn trades inside one bar and bypass the
        # minimum-hold window, so the entry path skips those bars.
        self._last_closed_candle: dict[tuple[str, str], int] = {}
        # Position inference is bar-driven, not poll-driven.  SL/TP monitoring
        # still runs on every poll using the latest forming-bar mark.
        self._last_position_candle: dict[str, int] = {}
        # Realized entry execution quality per trade (bps slippage, fill ratio).
        # These feed the Position Head's execution features and must match the
        # quantities the calibration corpus recorded.
        self._trade_entry_execution: dict[str, dict[str, float]] = {}

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.started_at = _utcnow().isoformat()
        self._task = asyncio.create_task(self._run())

    async def run(self) -> None:
        """Run in the foreground until ``stop()`` or task cancellation."""
        if not self._running:
            self._running = True
            self.started_at = _utcnow().isoformat()
        try:
            await self._run()
        finally:
            self._running = False
            self._heartbeat("stopped")
            self.inference.close()

    async def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._heartbeat("stopped")

    def _refresh_risk_controls(self) -> None:
        """Pick up ``s1 risk halt/resume/configure`` changes made in another process."""
        self.risk_limits = load_limits(self.database, self.risk_limits)
        self.risk_engine.limits = self.risk_limits
        self.kill_switch = load_kill_switch(self.database)
        if self.kill_switch.state.active:
            self.risk_engine.activate_kill_switch(
                self.kill_switch.state.reason or "persisted operator halt"
            )
        else:
            self.risk_engine.deactivate_kill_switch()

    async def _run(self) -> None:
        while self._running:
            prev_opened = self.opened
            prev_closed = self.closed
            try:
                self._refresh_risk_controls()
                for symbol in self.config.symbols:
                    for timeframe in self.config.timeframes:
                        if not self._running:
                            break
                        candles = await self.adapter.get_ohlcv(
                            symbol, timeframe, limit=self.config.candle_limit
                        )
                        await self.process_candles(symbol, timeframe, candles)
                self.iterations += 1
                self._heartbeat("running")
                self._maybe_periodic_calibration()
                now_mono = time.monotonic()
                trade_changed = (self.opened != prev_opened) or (self.closed != prev_closed)
                report_due = (
                    self._last_report_ts == 0.0
                    or (now_mono - self._last_report_ts) >= self.config.report_interval_seconds
                )
                if trade_changed or report_due:
                    print(self.format_periodic_report(), flush=True)
                    self._last_report_ts = now_mono
                await asyncio.sleep(self.config.poll_interval_seconds)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "trading_loop_error",
                    error=self.last_error,
                    iteration=self.iterations,
                    errors=self.errors,
                )
                self._heartbeat("degraded")
                await asyncio.sleep(self.config.poll_interval_seconds)

    def _maybe_periodic_calibration(self) -> None:
        """Re-run the calibration fit check on a timer, not only on trade close.

        Catches up a refit the trade-close path missed (loop restart, swallowed
        exception) and keeps the overlay lifecycle moving while no trades
        close.  Never calls ``calibration_monitor.push`` here: pushing would
        replay a stale alpha into the GRG early-warning state machine.  The
        auto-calibrator refuses to fit without new closed-trade observations,
        so this cannot re-arm a blocking overlay from a frozen window.
        """
        now_mono = time.monotonic()
        if (
            self._last_calibration_check_mono
            and (now_mono - self._last_calibration_check_mono)
            < self.config.calibration_check_interval_s
        ):
            return
        self._last_calibration_check_mono = now_mono
        if not self.config.auto_calibration_enabled:
            return
        status = self.calibration_status
        if status is None:
            return
        now_ms = int(_utcnow().timestamp() * 1000)
        with self.database.session() as session:
            self._run_auto_calibration(session, status, now_ms)

    async def process_candles(
        self, symbol: str, timeframe: str, candles: list[list[float]]
    ) -> None:
        """Process one symbol/timeframe; public for deterministic smoke tests."""
        if len(candles) < 30:
            raise ValueError(f"need at least 30 candles for {symbol} {timeframe}")
        # The final exchange candle may still be forming: infer strictly on closed bars,
        # while using the latest candle close as live mark price for PnL and stop monitoring.
        closed = candles[:-1]
        candle_ts = int(closed[-1][0])
        mark_price = _decimal(candles[-1][4])
        self._latest_marks[symbol] = mark_price
        with self.database.session() as session:
            trades = TradeRepository(session)
            open_for_symbol = trades.get_open(symbol)
            if open_for_symbol:
                for trade in open_for_symbol:
                    await self._manage_position(
                        session, trade, closed, mark_price, candle_ts
                    )
                return
            if self._last_traded_candle.get((symbol, timeframe)) == candle_ts:
                # Already traded this closed bar: never churn the same candle.
                self.skipped_bars += 1
                return
            if self._last_closed_candle.get((symbol, timeframe)) == candle_ts:
                # A position was closed on this closed bar: do not replace it
                # with a new entry on the same bar.
                self.skipped_bars += 1
                return
            bar_key = (symbol, timeframe)
            if self._last_evaluated_candle.get(bar_key) == candle_ts:
                # Already ran entry inference on this closed bar.
                self.skipped_bars += 1
                return
            guard_key = (timeframe, candle_ts)
            if self._entries_this_bar.get(guard_key, 0) >= self.config.max_entries_per_bar:
                # Portfolio concentration guard: the bar's entry budget is
                # already spent, so skip inference for the remaining symbols.
                self.skipped_bars += 1
                return
            await self._evaluate_entry(
                session, symbol, timeframe, closed, mark_price, candle_ts
            )
            signal_status = str(
                self._latest_signals.get(bar_key, {}).get("status", "")
            )
            if not signal_status.startswith("PAIRLOCKED") and signal_status != "KILL_SWITCH_ACTIVE":
                # Operator locks/halts are not market bars: re-check them on
                # the next poll so clearing the lock can resume trading.
                self._last_evaluated_candle[bar_key] = candle_ts
        self.last_heartbeat = _utcnow().isoformat()

    def _account_snapshot(self, trades_repo: TradeRepository, symbol: str) -> dict[str, Any]:
        """Realised/unrealised account state for risk gates (leveraged exposure)."""
        all_trades = trades_repo.list_trades()
        open_trades = [t for t in all_trades if t.is_open]
        realized = sum(
            (t.realized_profit or Decimal("0") for t in all_trades if not t.is_open),
            Decimal("0"),
        )
        balance = self.config.starting_balance + realized
        unrealized = Decimal("0")
        exposure = Decimal("0")
        for trade in open_trades:
            mark = self._latest_marks.get(trade.symbol)
            if mark is not None:
                direction = Decimal("1") if trade.side == "long" else Decimal("-1")
                unrealized += (mark - trade.entry_price) * trade.quantity * direction
            exposure += trade.entry_price * trade.quantity
        equity = balance + unrealized
        today = _utcnow().date()
        daily_pnl = sum(
            (
                t.realized_profit or Decimal("0")
                for t in all_trades
                if not t.is_open
                and t.close_date is not None
                and _utc_dt(t.close_date).date() == today
            ),
            Decimal("0"),
        )
        running = self.config.starting_balance
        peak = running
        for trade in sorted(
            (t for t in all_trades if not t.is_open),
            key=lambda t: _utc_dt(t.close_date or t.open_date),
        ):
            running += trade.realized_profit or Decimal("0")
            peak = max(peak, running)
        drawdown = float(current_drawdown(balance, peak))
        return {
            "balance": balance,
            "equity": equity,
            "exposure": exposure,
            "unrealized": unrealized,
            "realized": realized,
            "daily_pnl": daily_pnl,
            "drawdown_pct": drawdown,
            "consecutive_losses": consecutive_losses(
                all_trades,
                cooldown_minutes=self.risk_limits.max_consecutive_loss_cooldown_minutes,
            ),
            "pair_exposure": pair_exposure(open_trades, symbol),
            "open_positions": len(open_trades),
        }

    def _apply_calibration_overlay(self, decision):
        """Apply the live calibration map and conservative sizing policy.

        The overlay only rewrites the probability the model reported and, when
        a drifted window demands it, the stake / minimum profitable
        probability.  It never invents a direction and it expires on its own.
        """
        overlay = self.calibration_overlay
        if overlay is None or not overlay.is_active():
            return decision
        calibrated = overlay.calibrate_probability(decision.probability_profitable)
        updates: dict[str, Any] = {
            "probability_profitable": round(calibrated, 6),
        }
        action = str(decision.action)
        if action in {"GO_LONG", "GO_SHORT"}:
            updates["expected_return"] = round(
                overlay.calibrate_expected_return(decision.expected_return), 8
            )
            updates["recommended_stake"] = round(
                float(decision.recommended_stake) * overlay.stake_multiplier, 2
            )
            calibration_floor = clamp_entry_prob_floor(
                overlay.entry_prob_floor, self.entry_prob_ceiling
            )
            if calibrated < calibration_floor:
                updates["action"] = "DO_NOTHING"
                updates["expected_return"] = 0.0
                updates["recommended_stake"] = 0.0
                updates["reason_codes"] = list(
                    dict.fromkeys(
                        [*decision.reason_codes, "ONLINE_CALIBRATION_FLOOR"]
                    )
                )[:6]
        return decision.model_copy(update=updates)

    async def _evaluate_entry(
        self,
        session,
        symbol: str,
        timeframe: str,
        candles: list[list[float]],
        mark_price: Decimal,
        candle_ts: int,
    ) -> None:
        tf_mins = _timeframe_to_minutes(timeframe)
        trades_repo = TradeRepository(session)
        history = trades_repo.list_trades()
        active_locks = PairLockRepository(session).active_count(symbol)
        context = context_from_history(
            history, decision_ts=_utcnow(), active_pairlocks=active_locks, symbol=symbol
        )
        context["timeframe_mins"] = tf_mins
        decision = self.inference.evaluate_entry(
            symbol=symbol,
            timeframe=timeframe,
            ohlcv=candles,
            context=context,
            base_stake=float(self.config.stake),
            default_leverage=float(self.config.leverage),
        )
        decision = self._apply_calibration_overlay(decision)
        self.decisions += 1
        DecisionRepository(session).save(self._decision_record(decision, "entry"))
        await self.bus.publish(DecisionGenerated(decision_id=decision.decision_id))

        sig_state: dict[str, Any] = {
            "symbol": symbol,
            "timeframe": timeframe,
            "mark_price": float(mark_price),
            "action": str(decision.action),
            "confidence": float(decision.confidence),
            "probability_profitable": float(decision.probability_profitable),
            "entry_range_pct": float(decision.entry_range_pct),
            "expected_return": float(decision.expected_return),
            "stop_loss_pct": float(decision.recommended_stop_loss),
            "take_profit_pct": float(decision.recommended_take_profit),
            "recommended_stake": float(decision.recommended_stake),
            "action_probabilities": dict(decision.action_probabilities),
            "reason_codes": list(decision.reason_codes),
            "status": "NO_TRADE" if decision.action == "DO_NOTHING" else "SIGNAL",
        }
        self._latest_signals[(symbol, timeframe)] = sig_state

        logger.info(
            "entry_signal",
            symbol=symbol,
            timeframe=timeframe,
            mark=round(float(mark_price), 6),
            action=decision.action,
            confidence=round(float(decision.confidence), 4),
            p_prof=round(float(decision.probability_profitable), 4),
            range_pct=round(float(decision.entry_range_pct), 6),
            exp_ret=round(float(decision.expected_return), 5),
            sl_pct=round(float(decision.recommended_stop_loss) * 100.0, 2),
            tp_pct=round(float(decision.recommended_take_profit) * 100.0, 2),
            reasons=decision.reason_codes,
        )

        if decision.action == "DO_NOTHING":
            return
        if self.risk_engine.kill_switch_active:
            sig_state["status"] = "KILL_SWITCH_ACTIVE"
            self.last_error = f"kill switch active; skipped entry for {symbol}"
            return
        if active_locks > 0:
            # A pair lock blocks new exposure for this symbol even when the
            # model still emits an entry signal.
            sig_state["status"] = "PAIRLOCKED"
            self.last_error = f"pair lock active; skipped entry for {symbol}"
            logger.info(
                "entry_pairlocked",
                symbol=symbol,
                timeframe=timeframe,
                active_locks=active_locks,
                action=str(decision.action),
            )
            return

        trades = trades_repo
        snapshot = self._account_snapshot(trades, symbol)
        side = "long" if decision.action == "GO_LONG" else "short"
        stake = min(self.config.stake, _decimal(decision.recommended_stake))
        stake = max(stake, Decimal("0"))
        assessment = self.risk_engine.evaluate(
            action=decision.action,
            confidence=decision.confidence,
            expected_return=decision.expected_return,
            estimated_risk=decision.estimated_risk,
            stake=float(stake),
            leverage=float(self.config.leverage),
            symbol=symbol,
            open_positions=int(snapshot["open_positions"]),
            current_exposure=float(snapshot["exposure"]),
            daily_pnl=float(snapshot["daily_pnl"]),
            max_drawdown=float(snapshot["drawdown_pct"]),
            consecutive_losses=int(snapshot["consecutive_losses"]),
            pair_exposure=float(snapshot["pair_exposure"]),
            available_balance=float(max(Decimal("0"), snapshot["equity"] - snapshot["exposure"])),
            equity=float(snapshot["equity"]),
            stop_loss_pct=float(decision.recommended_stop_loss),
            take_profit_pct=float(decision.recommended_take_profit),
        )
        if not assessment.approved:
            self.last_error = f"risk rejected {symbol}: {','.join(assessment.reason_codes)}"
            sig_state["status"] = f"RISK_REJECT({','.join(assessment.reason_codes)})"
            logger.warning(
                "entry_risk_rejected",
                symbol=symbol,
                action=decision.action,
                confidence=round(float(decision.confidence), 4),
                reward_risk=round(assessment.risk_metrics.get("reward_risk", 0.0), 3),
                reasons=assessment.reason_codes,
            )
            return
        if stake <= 0:
            sig_state["status"] = "ZERO_STAKE"
            return

        trade_id = str(uuid.uuid4())
        order_side = "buy" if side == "long" else "sell"
        orders = OrderRepository(session)
        exchange_order_id: str | None = None
        order_status = "FILLED"
        if self.config.mode == "paper":
            entry_price = slipped_fill_price(
                mark_price,
                side="buy" if side == "long" else "sell",
                slippage_bps=self.config.slippage_bps,
            )
            quantity = stake * self.config.leverage / entry_price
            open_fee = fill_fee(entry_price, quantity, self.config.taker_fee)
        else:
            try:
                filled_order = await self.adapter.create_order(
                    symbol=symbol,
                    side=order_side,
                    order_type="market",
                    amount=stake * self.config.leverage / mark_price,
                    reduce_only=False,
                    client_order_id=f"s1-{trade_id[:24]}",
                )
            except Exception as exc:
                self.last_error = f"live entry rejected {symbol}: {exc}"
                sig_state["status"] = f"ORDER_REJECTED({type(exc).__name__})"
                return
            quantity = filled_order.filled or (
                stake * self.config.leverage / mark_price
            )
            entry_price = filled_order.average_price or filled_order.price or mark_price
            open_fee = filled_order.fee or entry_price * quantity * self.config.taker_fee
            exchange_order_id = filled_order.id
            order_status = filled_order.status
            if quantity <= 0:
                sig_state["status"] = "ORDER_UNFILLED"
                return
        stop_distance = _decimal(decision.recommended_stop_loss)
        take_distance = _decimal(decision.recommended_take_profit)
        stop_loss = (
            entry_price * (Decimal("1") - stop_distance)
            if side == "long"
            else entry_price * (Decimal("1") + stop_distance)
        )
        take_profit = (
            entry_price * (Decimal("1") + take_distance)
            if side == "long"
            else entry_price * (Decimal("1") - take_distance)
        )
        trade = trades.create(
            trade_id=trade_id,
            exchange=self.config.exchange,
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            quantity=quantity,
            stake_amount=stake,
            leverage=self.config.leverage,
            timeframe=timeframe,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trading_mode=self.config.mode,
        )
        trade.fees = open_fee
        # Realized entry slippage in basis points: |fill - reference| /
        # reference * 10_000.  This is the same quantity the calibration corpus
        # stores, so the Position Head sees a calibrated feature rather than a
        # hardcoded assumption.
        entry_slippage_bps = self._realized_entry_slippage_bps(
            reference_price=mark_price, fill_price=entry_price
        )
        self._trade_entry_execution[trade_id] = {
            "entry_slippage_bps": entry_slippage_bps,
            "partial_fill_ratio": 1.0,
        }
        trades.record_event(
            trade_id,
            "opened",
            {
                "decision_id": decision.decision_id,
                "entry_price": str(entry_price),
                "quantity": str(quantity),
                "open_fee": str(open_fee),
                "mode": self.config.mode,
                "entry_slippage_bps": round(entry_slippage_bps, 4),
                "partial_fill_ratio": 1.0,
            },
        )
        order = orders.create(
            exchange=self.config.exchange,
            symbol=symbol,
            side=order_side,
            order_type="market",
            amount=quantity,
            price=entry_price,
            trade_id=trade_id,
            trading_mode=self.config.mode,
            status="ACKNOWLEDGED",
        )
        orders.apply_exchange_state(
            order,
            status=order_status,
            filled=quantity,
            average_price=entry_price,
            exchange_order_id=exchange_order_id or f"paper-{uuid.uuid4().hex}",
        )
        orders.record_event(
            order,
            event_type="filled",
            payload={"paper": self.config.mode == "paper", "mode": self.config.mode},
        )
        self._last_traded_candle[(symbol, timeframe)] = candle_ts
        # Seed the position-inference cursor so the Position Head never
        # re-evaluates the entry candle; the next evaluation happens on the
        # following closed bar.
        self._last_position_candle[trade_id] = candle_ts
        self.opened += 1
        guard_key = (timeframe, candle_ts)
        self._entries_this_bar[guard_key] = self._entries_this_bar.get(guard_key, 0) + 1
        sig_state["status"] = f"OPENED({trade_id[:8]})"
        logger.info(
            "position_opened",
            trade_id=trade_id[:8],
            symbol=symbol,
            side=side.upper(),
            entry_price=round(float(entry_price), 6),
            stake=round(float(stake), 2),
            leverage=float(self.config.leverage),
            stop_loss=round(float(stop_loss), 6),
            take_profit=round(float(take_profit), 6),
            confidence=round(float(decision.confidence), 4),
        )
        await self.bus.publish(PositionOpened(trade_id=trade_id))

    def _realized_entry_slippage_bps(
        self, *, reference_price: Decimal, fill_price: Decimal
    ) -> float:
        """Realized entry slippage in bps against the pre-fill reference mark.

        Mirrors the calibration corpus definition
        (``|avg_fill - requested_price| / requested_price * 10_000``).  A
        zero/negative reference price yields 0.0 rather than a fabricated
        value.
        """
        if reference_price <= 0:
            return 0.0
        return abs(float((fill_price - reference_price) / reference_price)) * 10_000.0

    async def _manage_position(
        self,
        session,
        trade,
        candles: list[list[float]],
        mark_price: Decimal,
        candle_ts: int,
    ) -> None:
        entry = trade.entry_price
        direction = Decimal("1") if trade.side == "long" else Decimal("-1")
        unrealized = (mark_price - entry) * trade.quantity * direction
        unrealized_pct = float((mark_price - entry) / entry * direction)
        prev_mfe, prev_mae = self._trade_extrema.get(trade.id, (0.0, 0.0))
        mfe_pct = max(prev_mfe, max(0.0, unrealized_pct))
        mae_pct = max(prev_mae, max(0.0, -unrealized_pct))
        self._trade_extrema[trade.id] = (mfe_pct, mae_pct)
        mfe_giveback_pct = max(0.0, mfe_pct - max(0.0, unrealized_pct))

        opened_at = _utc_dt(trade.open_date)
        elapsed_minutes = max(0.0, (_utcnow() - opened_at).total_seconds() / 60.0)
        tf_mins = _timeframe_to_minutes(trade.timeframe)

        # --- Hard risk exits first: evaluated on every poll, using the latest
        # forming-bar mark, independent of the Position Head cadence. --------
        hit_stop = bool(
            trade.stop_loss is not None
            and (
                (trade.side == "long" and mark_price <= trade.stop_loss)
                or (trade.side == "short" and mark_price >= trade.stop_loss)
            )
        )
        hit_take = bool(
            trade.take_profit is not None
            and (
                (trade.side == "long" and mark_price >= trade.take_profit)
                or (trade.side == "short" and mark_price <= trade.take_profit)
            )
        )
        if hit_stop or hit_take:
            trade.unrealized_profit = unrealized
            await self._close_position(
                session,
                trade,
                mark_price,
                fraction=Decimal("1"),
                reason="stop_loss" if hit_stop else "take_profit",
                candle_ts=candle_ts,
            )
            return

        # --- Bar-driven Position Head inference. -----------------------------
        # The Position Head was trained on multi-hour checkpoints; evaluating
        # it seconds after entry is out of distribution and produced an
        # immediate EXIT on every live trade.  Inference therefore runs once
        # per newly closed candle, after the minimum-hold grace window, and
        # never twice for the same closed bar.
        grace_active = elapsed_minutes < self.config.min_hold_minutes
        last_bar = self._last_position_candle.get(trade.id)
        new_bar = last_bar != candle_ts
        if not new_bar:
            trade.unrealized_profit = unrealized
            self._mark_position_status(trade, "WAIT_BAR", unrealized_pct)
            return
        if grace_active:
            trade.unrealized_profit = unrealized
            self._last_position_candle[trade.id] = candle_ts
            self._mark_position_status(trade, "WAIT_GRACE", unrealized_pct)
            return
        if elapsed_minutes < self.config.min_position_eval_minutes:
            # The shipped Position Head never saw checkpoints this early
            # (training elapsed mean ~733 min). Keep it silent and let SL/TP
            # own the early hold instead of emitting an OOD EXIT.
            trade.unrealized_profit = unrealized
            self._last_position_candle[trade.id] = candle_ts
            self._mark_position_status(trade, "WAIT_MIN_ELAPSED", unrealized_pct)
            return

        # Position context must match entry context exactly, otherwise the
        # served feature vector drifts from the calibrated training
        # distribution (the old fallback put ``prior_avg_slippage_bps`` at
        # +4.2 sigma).
        history = TradeRepository(session).list_trades()
        active_locks = PairLockRepository(session).active_count(trade.symbol)
        context = context_from_history(
            history, decision_ts=_utcnow(), active_pairlocks=active_locks, symbol=trade.symbol
        )
        context["timeframe_mins"] = tf_mins
        # Execution-quality features: use the values recorded at fill time.
        # The fallback matches the calibration corpus' neutral values so a
        # trade opened before this bookkeeping existed does not become an
        # out-of-distribution outlier.
        execution = self._trade_entry_execution.get(trade.id) or {
            "entry_slippage_bps": _TRAINING_DEFAULT_SLIPPAGE_BPS,
            "partial_fill_ratio": 1.0,
        }
        decision = self.inference.evaluate_position(
            trade_id=trade.id,
            symbol=trade.symbol,
            timeframe=trade.timeframe,
            ohlcv=candles,
            position_state={
                "is_short": 1.0 if trade.side == "short" else 0.0,
                "unrealized_pnl_pct": unrealized_pct,
                "elapsed_minutes": elapsed_minutes,
                "elapsed_bars": elapsed_minutes / max(tf_mins, 1.0),
                "dist_to_stop_pct": abs(float((mark_price - (trade.stop_loss or entry)) / entry)),
                "leverage": float(trade.leverage),
                "mfe_pct": mfe_pct,
                "mae_pct": mae_pct,
                "mfe_giveback_pct": mfe_giveback_pct,
                "entry_slippage_bps": float(execution["entry_slippage_bps"]),
                "partial_fill_ratio": float(execution["partial_fill_ratio"]),
            },
            context=context,
        )
        self.decisions += 1
        DecisionRepository(session).save(
            self._decision_record(decision, "position", trade_id=trade.id)
        )
        await self.bus.publish(DecisionGenerated(decision_id=decision.decision_id))
        self._last_position_candle[trade.id] = candle_ts

        self._latest_pos_decisions[trade.id] = {
            "action": str(decision.action),
            "confidence": float(decision.confidence),
            "expected_remaining_return": float(decision.expected_remaining_return),
            "reason_codes": list(decision.reason_codes),
        }
        sig_key = (trade.symbol, trade.timeframe)
        if sig_key in self._latest_signals:
            self._latest_signals[sig_key]["mark_price"] = float(mark_price)
            self._latest_signals[sig_key]["status"] = (
                f"OPEN({trade.id[:8]} {decision.action} {unrealized_pct*100:+.2f}%)"
            )
        else:
            self._latest_signals[sig_key] = {
                "symbol": trade.symbol,
                "timeframe": trade.timeframe,
                "mark_price": float(mark_price),
                "action": f"POS:{decision.action}",
                "confidence": float(decision.confidence),
                "probability_profitable": 0.0,
                "expected_return": float(decision.expected_remaining_return),
                "stop_loss_pct": float(decision.recommended_stop_loss),
                "take_profit_pct": float(decision.recommended_take_profit),
                "recommended_stake": float(trade.stake_amount),
                "action_probabilities": dict(decision.action_probabilities),
                "reason_codes": list(decision.reason_codes),
                "status": f"OPEN({trade.id[:8]} {trade.side.upper()} {unrealized_pct*100:+.2f}%)",
            }
        logger.info(
            "position_signal",
            trade_id=trade.id[:8],
            symbol=trade.symbol,
            side=trade.side.upper(),
            mark=round(float(mark_price), 6),
            upnl_pct=round(unrealized_pct * 100.0, 2),
            action=decision.action,
            confidence=round(float(decision.confidence), 4),
            elapsed_minutes=round(elapsed_minutes, 1),
            reasons=decision.reason_codes,
        )

        # --- Trailing SL/TP: only ever tighten in the position's favour. -------
        recommended_stop = _decimal(decision.recommended_stop_loss)
        recommended_take = _decimal(decision.recommended_take_profit)
        trades_repo = TradeRepository(session)
        if recommended_stop > 0:
            new_stop = (
                mark_price * (Decimal("1") - recommended_stop)
                if trade.side == "long"
                else mark_price * (Decimal("1") + recommended_stop)
            )
            current_stop = trade.stop_loss
            if current_stop is None or (
                trade.side == "long" and new_stop > current_stop
            ) or (
                trade.side == "short" and new_stop < current_stop
            ):
                trade.stop_loss = new_stop
                trades_repo.record_event(
                    trade.id, "trailing_stop", {"stop_loss": str(new_stop)}
                )
        if recommended_take > 0:
            new_take = (
                mark_price * (Decimal("1") + recommended_take)
                if trade.side == "long"
                else mark_price * (Decimal("1") - recommended_take)
            )
            current_take = trade.take_profit
            if current_take is None or (
                trade.side == "long" and new_take > current_take
            ) or (
                trade.side == "short" and new_take < current_take
            ):
                trade.take_profit = new_take
                trades_repo.record_event(
                    trade.id, "trailing_take_profit", {"take_profit": str(new_take)}
                )

        if decision.action == "EXIT":
            streak = self._exit_streak.get(trade.id, 0) + 1
            self._exit_streak[trade.id] = streak
            required = max(1, int(self.config.position_exit_confirmations))
            if streak < required:
                trade.unrealized_profit = unrealized
                self._mark_position_status(
                    trade, f"WAIT_EXIT_CONFIRM({streak}/{required})", unrealized_pct
                )
                return
            await self._close_position(
                session,
                trade,
                mark_price,
                fraction=Decimal("1"),
                reason="model_exit",
                candle_ts=candle_ts,
            )
            return
        self._exit_streak.pop(trade.id, None)
        if decision.action == "REDUCE_POSITION":
            await self._close_position(
                session,
                trade,
                mark_price,
                fraction=self.config.reduce_fraction,
                reason="model_reduce",
                candle_ts=candle_ts,
            )
            return
        if decision.action == "INCREASE_POSITION":
            await self._increase_position(session, trade, mark_price, decision)
            return
        trade.unrealized_profit = unrealized

    def _mark_position_status(
        self, trade, status: str, unrealized_pct: float
    ) -> None:
        """Surface a non-inference position state (grace/bar wait) to the UI."""
        entry = self._latest_pos_decisions.setdefault(
            trade.id,
            {
                "action": "HOLD",
                "confidence": 0.0,
                "expected_remaining_return": 0.0,
                "reason_codes": [],
            },
        )
        entry["status"] = status
        sig_key = (trade.symbol, trade.timeframe)
        if sig_key in self._latest_signals:
            self._latest_signals[sig_key]["mark_price"] = float(
                self._latest_marks.get(trade.symbol, 0.0)
            )
            self._latest_signals[sig_key]["status"] = (
                f"OPEN({trade.id[:8]} {status} {unrealized_pct*100:+.2f}%)"
            )

    def _record_calibration_observation(
        self, session, trade, net: Decimal
    ) -> None:
        """Feed one closed trade to the online calibration monitor.

        Predictions come from the entry decision that opened the trade.  When
        the decision row is missing (legacy trades) the observation still
        contributes to PnL/GRG metrics but not to the ECE (prediction-based)
        terms.
        """
        opened = session.scalar(
            select(TradeEvent)
            .where(TradeEvent.trade_id == trade.id, TradeEvent.event_type == "opened")
            .order_by(TradeEvent.id)
            .limit(1)
        )
        decision = None
        if opened is not None:
            decision_id = (opened.payload or {}).get("decision_id")
            if decision_id:
                decision = session.get(System1Decision, decision_id)
        stake = float(trade.stake_amount or 0.0)
        realized_return = (float(net) / stake) if stake > 0 else 0.0
        observation = CalibrationObservation(
            trade_id=str(trade.id),
            symbol=str(trade.symbol),
            side=str(trade.side),
            realized_return=realized_return,
            realized_pnl=float(net),
            stake=stake,
            timestamp_ms=int(_utcnow().timestamp() * 1000),
            predicted_prob_profitable=(
                float(decision.probability_profitable) if decision is not None else None
            ),
            predicted_expected_return=(
                float(decision.expected_return) if decision is not None else None
            ),
        )
        status = self.calibration_monitor.push(observation)
        self.calibration_status = status
        now_ms = observation.timestamp_ms
        self.calibration_monitor.save(self.config.calibration_state_path)
        try:
            ConfigRepository(session).set("calibration.online", status.to_dict())
        except Exception:  # pragma: no cover - never let telemetry break trading
            logger.warning("online_calibration_status_persist_failed")
        if status.recalibration_required and self.calibration_monitor.should_emit_request(now_ms):
            request = self.calibration_monitor.build_request(now_ms)
            path = self.config.calibration_request_path
            try:
                out = Path(path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps(request.to_dict(), indent=2, sort_keys=True),
                    encoding="utf-8",
                )
            except OSError:  # pragma: no cover - disk guard
                logger.warning("online_calibration_request_write_failed", path=path)
            logger.warning(
                "online_calibration_recalibration_requested",
                reasons=status.reasons,
                proposals=status.proposals,
                n_observations=status.n_observations,
                ece=status.expected_calibration_error,
                ewi=status.ewi,
            )
        self._run_auto_calibration(session, status, now_ms)

    def _run_auto_calibration(self, session, status, now_ms: int) -> None:
        """Fit the live overlay and schedule an artifact rebuild when due.

        Fitting is cheap and synchronous.  The rebuild shells out to the
        calibration script, so it runs in a background task and the trading
        loop keeps polling candles while it works.
        """
        if not self.config.auto_calibration_enabled:
            return
        try:
            result = self.auto_calibrator.maybe_calibrate(
                status=status,
                observations=self.calibration_monitor.observations,
                now_ms=now_ms,
            )
        except Exception:  # pragma: no cover - never let telemetry break trading
            logger.exception("online_calibration_overlay_fit_failed")
            return
        if not result.triggered:
            return
        self.calibration_overlay = result.overlay
        try:
            ConfigRepository(session).set(
                "calibration.auto", result.overlay.to_dict()
            )
        except Exception:  # pragma: no cover - persistence is best-effort
            logger.warning("online_calibration_overlay_persist_failed")
        if result.rebuild_scheduled:
            self._schedule_auto_rebuild(status.n_observations, now_ms)

    def _schedule_auto_rebuild(self, n_observations: int, now_ms: int) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - synchronous unit-test path
            return
        task = loop.create_task(self._auto_rebuild(n_observations, now_ms))
        self._calibration_tasks.add(task)
        task.add_done_callback(self._calibration_tasks.discard)

    async def _auto_rebuild(self, n_observations: int, now_ms: int) -> None:
        result = await asyncio.to_thread(
            self.auto_calibrator.run_rebuild,
            now_ms,
            n_observations=n_observations,
        )
        if result.get("status") == "success":
            result["model_reloaded"] = self._reload_model_artifact()
        self.last_auto_calibration = result
        logger.warning(
            "online_calibration_auto_rebuild_finished",
            status=result.get("status"),
            restored=result.get("restored"),
            model_reloaded=result.get("model_reloaded"),
        )

    def _reload_model_artifact(self) -> bool:
        """Hot-swap the running model after a successful recalibration."""
        model = self.inference.model
        reload_fn = getattr(model, "reload", None)
        if not callable(reload_fn):
            return False
        try:
            reload_fn()
            return True
        except Exception:  # pragma: no cover - keep serving the last good model
            logger.exception("online_calibration_model_reload_failed")
            return False

    async def _close_position(
        self,
        session,
        trade,
        mark_price: Decimal,
        *,
        fraction: Decimal,
        reason: str,
        candle_ts: int | None = None,
    ) -> None:
        """Close all or part of ``trade`` at the current mark (paper or live)."""
        fraction = min(max(fraction, Decimal("0")), Decimal("1"))
        close_qty = trade.quantity * fraction
        if close_qty <= 0:
            return
        direction = Decimal("1") if trade.side == "long" else Decimal("-1")
        entry = trade.entry_price
        full_close = fraction >= Decimal("1") or close_qty >= trade.quantity
        if self.config.mode == "paper":
            exit_price = slipped_fill_price(
                mark_price,
                side="sell" if trade.side == "long" else "buy",
                slippage_bps=self.config.slippage_bps,
            )
            close_fee = fill_fee(exit_price, close_qty, self.config.taker_fee)
            exchange_order_id = f"paper-{uuid.uuid4().hex}"
            order_status = "FILLED"
        else:
            try:
                info = await self.adapter.create_order(
                    symbol=trade.symbol,
                    side="sell" if trade.side == "long" else "buy",
                    order_type="market",
                    amount=close_qty,
                    reduce_only=True,
                    client_order_id=f"s1-{trade.id[:20]}-x{int(time.time() * 1000) % 100000}",
                )
            except Exception as exc:  # pragma: no cover - exchange failure path
                self.last_error = f"live exit rejected {trade.symbol}: {exc}"
                return
            exit_price = info.average_price or info.price or mark_price
            close_fee = info.fee or exit_price * close_qty * self.config.taker_fee
            exchange_order_id = info.id
            order_status = info.status
        open_fee_share = (trade.fees or Decimal("0")) * fraction
        net = trade_net(
            entry,
            exit_price,
            close_qty,
            direction=direction,
            open_fee_share=open_fee_share,
            close_fee=close_fee,
        )
        orders = OrderRepository(session)
        order = orders.create(
            exchange=self.config.exchange,
            symbol=trade.symbol,
            side="sell" if trade.side == "long" else "buy",
            order_type="market",
            amount=close_qty,
            price=exit_price,
            trade_id=trade.id,
            reduce_only=True,
            trading_mode=self.config.mode,
            status="ACKNOWLEDGED",
        )
        orders.apply_exchange_state(
            order,
            status=order_status,
            filled=close_qty,
            average_price=exit_price,
            exchange_order_id=exchange_order_id,
        )
        orders.record_event(
            order,
            event_type="filled",
            payload={"mode": self.config.mode, "reduce_only": True},
        )
        trades_repo = TradeRepository(session)
        if full_close:
            trades_repo.close(
                trade.id,
                exit_price=exit_price,
                realized_profit=net,
                fees=close_fee,
                exit_reason=reason,
            )
            self._trade_extrema.pop(trade.id, None)
            self._latest_pos_decisions.pop(trade.id, None)
            self._last_position_candle.pop(trade.id, None)
            self._trade_entry_execution.pop(trade.id, None)
            self._exit_streak.pop(trade.id, None)
            self._record_calibration_observation(session, trade, net)
            snapshot = self._account_snapshot(trades_repo, trade.symbol)
            EquityRepository(session).snapshot(
                equity=snapshot["equity"],
                balance=snapshot["balance"],
                exposure=snapshot["exposure"],
                unrealized_pnl=snapshot["unrealized"],
                realized_pnl=snapshot["realized"],
            )
            if candle_ts is not None:
                # Mark the bar as "closed a position here" so the entry path
                # does not reopen on the same closed bar.
                self._last_closed_candle[(trade.symbol, trade.timeframe)] = candle_ts
            self.closed += 1
        else:
            # Partial reduce: book the slice's PnL and roll fees/quantity forward.
            trade.quantity = trade.quantity - close_qty
            trade.realized_profit = (trade.realized_profit or Decimal("0")) + net
            trade.fees = (trade.fees or Decimal("0")) - open_fee_share + close_fee
            trades_repo.record_event(
                trade.id,
                "reduced",
                {
                    "quantity": str(close_qty),
                    "exit_price": str(exit_price),
                    "realized_profit": str(net),
                },
            )
            self.reduced += 1
        logger.info(
            "position_closed" if full_close else "position_reduced",
            trade_id=trade.id[:8],
            symbol=trade.symbol,
            side=trade.side.upper(),
            exit_price=round(float(exit_price), 6),
            net_pnl=round(float(net), 4),
            reason=reason,
            fraction=float(fraction),
        )
        if full_close:
            await self.bus.publish(PositionClosed(trade_id=trade.id))

    async def _increase_position(
        self,
        session,
        trade,
        mark_price: Decimal,
        decision: PositionDecision,
    ) -> None:
        """Scale into an existing position by ``increase_fraction`` of the stake.

        Routed through the same RiskEngine gate as entries: the increment does
        not consume a new position slot (``uses_new_slot=False`` -- the slot
        limit bounds diversification, and with one slot per pair a full book
        would otherwise block every scale-in), but every capital limit
        (per-trade stake, order size, total and per-pair exposure) applies to
        the increment against the live account snapshot.
        """
        add_stake = trade.stake_amount * self.config.increase_fraction
        if add_stake <= 0:
            return
        snapshot = self._account_snapshot(TradeRepository(session), trade.symbol)
        assessment = self.risk_engine.evaluate(
            action="INCREASE_POSITION",
            confidence=decision.confidence,
            expected_return=decision.expected_remaining_return,
            estimated_risk=0.0,
            stake=float(add_stake),
            leverage=float(trade.leverage),
            symbol=trade.symbol,
            open_positions=int(snapshot["open_positions"]),
            uses_new_slot=False,
            current_exposure=float(snapshot["exposure"]),
            daily_pnl=float(snapshot["daily_pnl"]),
            max_drawdown=float(snapshot["drawdown_pct"]),
            consecutive_losses=int(snapshot["consecutive_losses"]),
            pair_exposure=float(snapshot["pair_exposure"]),
            available_balance=float(max(Decimal("0"), snapshot["equity"] - snapshot["exposure"])),
            equity=float(snapshot["equity"]),
            stop_loss_pct=float(decision.recommended_stop_loss),
            take_profit_pct=float(decision.recommended_take_profit),
        )
        if not assessment.approved:
            reasons = ",".join(assessment.reason_codes)
            self.last_error = f"risk rejected increase {trade.symbol}: {reasons}"
            direction = Decimal("1") if trade.side == "long" else Decimal("-1")
            unrealized_pct = float(
                (mark_price - trade.entry_price) / trade.entry_price * direction
            )
            self._mark_position_status(trade, f"RISK_REJECT({reasons})", unrealized_pct)
            logger.warning(
                "increase_risk_rejected",
                trade_id=trade.id[:8],
                symbol=trade.symbol,
                add_stake=round(float(add_stake), 2),
                reasons=assessment.reason_codes,
            )
            return
        if self.config.mode == "paper":
            fill_price = slipped_fill_price(
                mark_price,
                side="buy" if trade.side == "long" else "sell",
                slippage_bps=self.config.slippage_bps,
            )
            add_qty = add_stake * trade.leverage / fill_price
            fee = fill_fee(fill_price, add_qty, self.config.taker_fee)
            exchange_order_id = f"paper-{uuid.uuid4().hex}"
            order_status = "FILLED"
        else:
            try:
                info = await self.adapter.create_order(
                    symbol=trade.symbol,
                    side="buy" if trade.side == "long" else "sell",
                    order_type="market",
                    amount=add_stake * trade.leverage / mark_price,
                    reduce_only=False,
                    client_order_id=f"s1-{trade.id[:20]}-i{int(time.time() * 1000) % 100000}",
                )
            except Exception as exc:  # pragma: no cover - exchange failure path
                self.last_error = f"live increase rejected {trade.symbol}: {exc}"
                return
            add_qty = info.filled or (add_stake * trade.leverage / mark_price)
            fill_price = info.average_price or info.price or mark_price
            fee = info.fee or fill_price * add_qty * self.config.taker_fee
            exchange_order_id = info.id
            order_status = info.status
        if add_qty <= 0:
            return
        total_qty = trade.quantity + add_qty
        trade.entry_price = (
            trade.entry_price * trade.quantity + fill_price * add_qty
        ) / total_qty
        trade.quantity = total_qty
        trade.stake_amount = trade.stake_amount + add_stake
        trade.fees = (trade.fees or Decimal("0")) + fee
        orders = OrderRepository(session)
        order = orders.create(
            exchange=self.config.exchange,
            symbol=trade.symbol,
            side="buy" if trade.side == "long" else "sell",
            order_type="market",
            amount=add_qty,
            price=fill_price,
            trade_id=trade.id,
            reduce_only=False,
            trading_mode=self.config.mode,
            status="ACKNOWLEDGED",
        )
        orders.apply_exchange_state(
            order,
            status=order_status,
            filled=add_qty,
            average_price=fill_price,
            exchange_order_id=exchange_order_id,
        )
        orders.record_event(
            order,
            event_type="filled",
            payload={"mode": self.config.mode, "increase": True},
        )
        TradeRepository(session).record_event(
            trade.id,
            "increased",
            {"quantity": str(add_qty), "fill_price": str(fill_price)},
        )
        logger.info(
            "position_increased",
            trade_id=trade.id[:8],
            symbol=trade.symbol,
            add_qty=round(float(add_qty), 8),
            fill_price=round(float(fill_price), 6),
        )

    def format_periodic_report(self) -> str:
        """Render a periodic signals + open-positions PnL table matching ``scripts/check_open_profit.py``."""
        ts = _utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        with self.database.session() as session:
            trades_repo = TradeRepository(session)
            open_trades = trades_repo.get_open()
            all_trades = trades_repo.list_trades(open_only=False)
            closed_trades = [t for t in all_trades if not t.is_open]
            closed_pnl = sum((float(t.realized_profit or 0.0) for t in closed_trades), 0.0)

            rows: list[dict[str, Any]] = []
            total_stake = 0.0
            total_pnl_abs = 0.0
            long_pnl = 0.0
            short_pnl = 0.0
            long_n = 0
            short_n = 0
            fee_rate = float(self.config.taker_fee)

            for t in open_trades:
                symbol = str(t.symbol)
                curr_dec = self._latest_marks.get(symbol)
                curr = float(curr_dec) if curr_dec is not None else None
                entry_price = float(t.entry_price)
                stake = float(t.stake_amount)
                qty = float(t.quantity)
                is_short = str(t.side).lower() == "short"
                lev = float(t.leverage or 1.0)
                open_fee = float(t.fees or 0.0)
                funding = float(t.funding_fees or 0.0)

                if curr is not None and entry_price > 0:
                    gross = (entry_price - curr) * qty if is_short else (curr - entry_price) * qty
                    exit_fee_est = curr * qty * fee_rate
                    pnl_abs = gross - open_fee - exit_fee_est + funding
                    pnl_pct = (pnl_abs / stake * 100.0) if stake > 0 else 0.0
                else:
                    pnl_abs = float(t.unrealized_profit or 0.0)
                    pnl_pct = (pnl_abs / stake * 100.0) if stake > 0 else 0.0

                total_stake += stake
                total_pnl_abs += pnl_abs
                if is_short:
                    short_n += 1
                    short_pnl += pnl_abs
                else:
                    long_n += 1
                    long_pnl += pnl_abs

                stop_loss = float(t.stop_loss) if t.stop_loss is not None else None
                take_profit = float(t.take_profit) if t.take_profit is not None else None
                if stop_loss is not None and curr is not None and curr > 0:
                    sl_dist_pct = ((curr - stop_loss) / curr * 100.0) if not is_short else ((stop_loss - curr) / curr * 100.0)
                else:
                    sl_dist_pct = None
                if take_profit is not None and curr is not None and curr > 0:
                    tp_dist_pct = ((take_profit - curr) / curr * 100.0) if not is_short else ((curr - take_profit) / curr * 100.0)
                else:
                    tp_dist_pct = None

                pos_sig = self._latest_pos_decisions.get(str(t.id), {})
                pos_act = (
                    f"{pos_sig['action']}({pos_sig['confidence']:.2f})"
                    if pos_sig
                    else "-"
                )
                rows.append(
                    {
                        "id": str(t.id),
                        "symbol": symbol,
                        "side": "SHORT" if is_short else "LONG",
                        "leverage": lev,
                        "entry_price": entry_price,
                        "current_rate": curr,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "sl_dist_pct": sl_dist_pct,
                        "tp_dist_pct": tp_dist_pct,
                        "stake": stake,
                        "pnl_abs": pnl_abs,
                        "pnl_pct": pnl_pct,
                        "age": _age_str(t.open_date),
                        "pos_act": pos_act,
                    }
                )

        rows.sort(key=lambda r: r["pnl_pct"], reverse=True)
        total_pnl_pct = (total_pnl_abs / total_stake * 100.0) if total_stake > 0 else 0.0

        lines: list[str] = [
            f"\n[{ts}] Iter #{self.iterations} | Decisions: {self.decisions} | "
            f"Open Trades: {len(rows)} (Long: {long_n}, Short: {short_n}) | Exchange: {self.config.exchange}",
            f"Total Stake: {total_stake:.2f} USDT | "
            f"Unrealized PnL: {total_pnl_abs:+.4f} USDT ({total_pnl_pct:+.2f}%) | "
            f"Long: {long_pnl:+.4f} | Short: {short_pnl:+.4f}",
            f"Closed Trades: {len(closed_trades)} | Realized PnL: {closed_pnl:+.4f} USDT",
        ]

        if self._latest_signals:
            sig_hdr = (
                f"{'SYMBOL':<18} {'TF':<4} {'MARK':>11} {'SIGNAL':<11} {'CONF':>6} "
                f"{'P_PROF':>7} {'L/S/N PROBS':<17} {'SL%/TP%':<12} {'STATUS'}"
            )
            lines.append("-" * len(sig_hdr))
            lines.append(sig_hdr)
            lines.append("-" * len(sig_hdr))
            for s in self._latest_signals.values():
                probs = s.get("action_probabilities") or {}
                p_str = (
                    f"{probs.get('GO_LONG', 0.0):.2f}/"
                    f"{probs.get('GO_SHORT', 0.0):.2f}/"
                    f"{probs.get('DO_NOTHING', 0.0):.2f}"
                )
                sl_tp = f"{s['stop_loss_pct']*100:.2f}/{s['take_profit_pct']*100:.2f}"
                reason_tag = ",".join(s.get("reason_codes") or [])
                status_txt = f"{s['status']} [{reason_tag}]" if reason_tag else str(s["status"])
                lines.append(
                    f"{s['symbol']:<18} {s['timeframe']:<4} {s['mark_price']:>11.6g} "
                    f"{s['action']:<11} {s['confidence']:>6.3f} {s['probability_profitable']:>7.3f} "
                    f"{p_str:<17} {sl_tp:<12} {status_txt}"
                )

        if not rows:
            lines.append("No open trades.")
            return "\n".join(lines)

        header = (
            f"{'ID':<8}  {'SYMBOL':<18} {'SIDE':<5} {'LEV':>4} {'ENTRY':>11} {'CURR':>11} "
            f"{'STOP_LOSS':>11} {'TP':>11} {'SL_DIST':>8} {'TP_DIST':>8} {'STAKE':>8} "
            f"{'PNL USDT':>10} {'PNL %':>8} {'AGE':>6} {'POS_SIG':<14}"
        )
        lines.append("-" * len(header))
        lines.append(header)
        lines.append("-" * len(header))
        for r in rows:
            curr_s = f"{r['current_rate']:.6g}" if r["current_rate"] is not None else "n/a"
            sl_s = f"{r['stop_loss']:.6g}" if r["stop_loss"] is not None else "n/a"
            tp_s = f"{r['take_profit']:.6g}" if r["take_profit"] is not None else "n/a"
            dist_s = f"{r['sl_dist_pct']:+.2f}%" if r["sl_dist_pct"] is not None else "n/a"
            tp_dist_s = f"{r['tp_dist_pct']:+.2f}%" if r["tp_dist_pct"] is not None else "n/a"
            lines.append(
                f"{r['id'][:8]:<8}  {r['symbol']:<18} {r['side']:<5} {r['leverage']:>3.0f}x "
                f"{r['entry_price']:>11.6g} {curr_s:>11} {sl_s:>11} {tp_s:>11} {dist_s:>8} {tp_dist_s:>8} "
                f"{r['stake']:>8.2f} {r['pnl_abs']:>+10.4f} {r['pnl_pct']:>+7.2f}% {r['age']:>6} {r['pos_act']:<14}"
            )
        return "\n".join(lines)

    @staticmethod
    def _decision_record(decision, kind: str, trade_id: str | None = None) -> dict:
        return {
            "id": decision.decision_id,
            "symbol": decision.symbol,
            "timeframe": decision.timeframe,
            "decision_type": kind,
            "action": str(decision.action),
            "confidence": _decimal(decision.confidence),
            "probability_profitable": _decimal(
                getattr(decision, "probability_profitable", 0.0)
            ),
            "expected_return": _decimal(
                getattr(decision, "expected_return", getattr(decision, "expected_remaining_return", 0.0))
            ),
            "estimated_risk": _decimal(getattr(decision, "estimated_risk", 0.0)),
            "recommended_stake": _decimal(getattr(decision, "recommended_stake", 0.0)),
            "recommended_leverage": _decimal(getattr(decision, "recommended_leverage", 1.0)),
            "model_name": decision.model_name,
            "model_version": decision.model_version,
            "feature_version": decision.feature_version,
            "reason_codes": decision.reason_codes,
            "action_probabilities": decision.action_probabilities,
            "trade_id": trade_id,
            "inference_latency_ms": _decimal(decision.inference_latency_ms),
            "trading_mode": "paper",
        }

    def _heartbeat(self, status: str) -> None:
        self.last_heartbeat = _utcnow().isoformat()
        payload = self.status()
        payload["status"] = status
        with self.database.session() as session:
            ConfigRepository(session).set("trading.loop", payload)

    def status(self) -> dict[str, Any]:
        return {
            "status": "running" if self._running else "stopped",
            "mode": self.config.mode,
            "symbols": self.config.symbols,
            "timeframes": self.config.timeframes,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "last_heartbeat": self.last_heartbeat,
            "last_error": self.last_error,
            "iterations": self.iterations,
            "decisions": self.decisions,
            "opened": self.opened,
            "closed": self.closed,
            "errors": self.errors,
            "calibration": self.calibration_status.to_dict(),
            "calibration_overlay": self.calibration_overlay.to_dict(),
            "auto_calibration": self.last_auto_calibration,
        }


__all__ = ["PaperTradingLoop", "TradingConfig"]
