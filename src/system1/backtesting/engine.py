"""Backtesting engine: event-driven replay with shared System 1 interface (Spec §9)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from system1.core.events import EventBus
from system1.core.exceptions import ModelError
from system1.execution.accounting import fill_fee, trade_net
from system1.market_data.candles import CandleService
from system1.market_data.timeframes import timeframe_to_ms
from system1.models.base import System1Model
from system1.models.contracts import EntryDecision
from system1.models.inference import InferenceEngine
from system1.risk import RiskEngine, RiskLimits


@dataclass
class BacktestConfig:
    model_name: str
    model_version: str
    symbol: str
    timeframe: str
    start_ms: int
    end_ms: int
    stake: Decimal
    leverage: Decimal
    initial_balance: Decimal = Decimal("10000")
    taker_fee: Decimal = Decimal("0.00055")
    slippage_bps: Decimal = Decimal("2")
    # Per-bar funding rate on open notional (Tier B forecast). Position
    # perspective: a long pays a positive rate, a short receives it. Default 0.
    funding_rate: Decimal = Decimal("0")
    # Bars of history fed to the model per decision — mirrors the live loop's
    # ``TradingConfig.candle_limit`` (120). Bounds inference cost to O(bars)
    # instead of O(n²) over long backtest windows.
    history_bars: int = 120
    exchange: str = "bybit"
    risk: RiskLimits = field(default_factory=RiskLimits)
    # Model-level confidence gate (``system1.confidence_threshold``).  This is
    # the *same* gate the live trading loop applies: a decision below it is an
    # abstention.  It is deliberately separate from ``risk.min_confidence``,
    # which is the risk-engine gate applied to an already-produced signal.
    confidence_threshold: float = 0.0


@dataclass
class BacktestState:
    balance: Decimal
    open_trades: dict[str, dict] = field(default_factory=dict)
    equity_curve: list[tuple[int, Decimal]] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)


@dataclass
class BacktestMetrics:
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    gross_profit: Decimal = Decimal("0")
    gross_loss: Decimal = Decimal("0")
    net_profit: Decimal = Decimal("0")
    total_fees: Decimal = Decimal("0")
    total_funding: Decimal = Decimal("0")
    win_rate: float = 0.0
    profit_factor: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_trade_return: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    expectancy: float = 0.0
    avg_holding_bars: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    long_performance: dict = field(default_factory=dict)
    short_performance: dict = field(default_factory=dict)


class BacktestEngine:
    def __init__(
        self,
        model: System1Model,
        candle_service: CandleService,
        *,
        config: BacktestConfig,
        risk_limits: RiskLimits | None = None,
    ) -> None:
        self.config = config
        self.candle_service = candle_service
        self.inference = InferenceEngine(
            model,
            timeout_ms=1000,
            confidence_threshold=config.confidence_threshold,
        )
        self.risk_engine = RiskEngine(risk_limits or config.risk or RiskLimits())
        self.state = BacktestState(balance=config.initial_balance)
        self.bus = EventBus()
        self._last_close: dict[str, Decimal] = {}
        self._total_funding = Decimal("0")

    def run(self) -> BacktestMetrics:
        candles = self.candle_service.query(
            exchange=self.config.exchange,
            symbol=self.config.symbol,
            timeframe=self.config.timeframe,
            start=self.config.start_ms,
            end=self.config.end_ms,
        )
        if not candles:
            raise ValueError("no candles for backtest range")

        step = timeframe_to_ms(self.config.timeframe)
        window = self.config.history_bars
        for i, candle in enumerate(candles):
            ts = int(candle[0])
            if ts + step > self.config.end_ms:
                break
            history = candles[max(0, i + 1 - window): i + 1]
            self._process_candle(ts, candle, history)

        return self._compute_metrics()

    def run_portfolio(self, symbols: list[str]) -> BacktestMetrics:
        """Tier B: multi-symbol portfolio replay with one shared balance.

        Candles are interleaved by timestamp; each symbol's open trades are
        evaluated against its own candle only (a BTC position is never stopped
        out by an ETH wick); risk limits — max_open_positions, exposure caps —
        apply to the shared portfolio state, exactly as in the live loop.
        """
        per_symbol: dict[str, list[list[float]]] = {}
        for symbol in symbols:
            candles = self.candle_service.query(
                exchange=self.config.exchange,
                symbol=symbol,
                timeframe=self.config.timeframe,
                start=self.config.start_ms,
                end=self.config.end_ms,
            )
            if candles:
                per_symbol[symbol] = candles
        if not per_symbol:
            raise ValueError("no candles for backtest range")

        step = timeframe_to_ms(self.config.timeframe)
        timeline: dict[int, list[tuple[str, int, list[float]]]] = {}
        for symbol, candles in per_symbol.items():
            for index, candle in enumerate(candles):
                ts = int(candle[0])
                if ts + step > self.config.end_ms:
                    break
                timeline.setdefault(ts, []).append((symbol, index, candle))

        window = self.config.history_bars
        for ts in sorted(timeline):
            for symbol, index, candle in timeline[ts]:
                history = per_symbol[symbol][max(0, index + 1 - window): index + 1]
                self._process_candle(ts, candle, history, symbol=symbol)
        return self._compute_metrics()

    def _process_candle(
        self, ts: int, candle: list[float], history: list[list[float]], symbol: str | None = None
    ) -> None:
        symbol = symbol or self.config.symbol
        # Update open positions for this symbol only
        self._update_positions(ts, candle, symbol=symbol)

        # Evaluate entry
        if len(self.state.open_trades) < self.risk_engine.limits.max_open_positions:
            try:
                decision = self.inference.evaluate_entry(
                    symbol=symbol,
                    timeframe=self.config.timeframe,
                    ohlcv=history,
                    context={
                        "timeframe_mins": timeframe_to_ms(self.config.timeframe) / 60_000.0
                    },
                    base_stake=float(self.config.stake),
                    default_leverage=float(self.config.leverage),
                )
            except ModelError:
                # Mirror the live loop: a slow inference is a skipped bar,
                # never a crash of the run.
                return
            if decision.action != "DO_NOTHING":
                self._execute_entry(decision, ts, candle, history, symbol=symbol)

    def _risk_state(self, ts: int, symbol: str | None = None) -> dict[str, Any]:
        """Real account state for the risk engine at decision time."""
        symbol = symbol or self.config.symbol
        exposure = sum(
            (t["entry_price"] * t["quantity"] for t in self.state.open_trades.values()),
            Decimal("0"),
        )
        pair_exposure = sum(
            (
                t["entry_price"] * t["quantity"]
                for t in self.state.open_trades.values()
                if t["symbol"] == symbol
            ),
            Decimal("0"),
        )
        equity = (
            self.state.equity_curve[-1][1]
            if self.state.equity_curve
            else self.state.balance
        )

        day_start = (
            datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp()
            * 1000.0
        )
        daily_pnl = sum(
            (t["net_pnl"] for t in self.state.trades if t["exit_ts"] >= day_start),
            Decimal("0"),
        )

        consecutive_losses = 0
        for trade in reversed(self.state.trades):
            if trade["net_pnl"] > 0:
                break
            consecutive_losses += 1

        peak = equity
        for _, value in self.state.equity_curve:
            peak = max(peak, value)
        max_drawdown_pct = (
            float((peak - equity) / peak * Decimal("100")) if peak > 0 else 0.0
        )
        return {
            "exposure": exposure,
            "pair_exposure": pair_exposure,
            "equity": equity,
            "daily_pnl": daily_pnl,
            "consecutive_losses": consecutive_losses,
            "max_drawdown_pct": max_drawdown_pct,
        }

    def _execute_entry(
        self,
        decision: EntryDecision,
        ts: int,
        candle: list[float],
        history: list[list[float]],
        symbol: str | None = None,
    ) -> None:
        symbol = symbol or self.config.symbol
        risk_state = self._risk_state(ts, symbol=symbol)
        # Risk check
        assessment = self.risk_engine.evaluate(
            action=decision.action,
            confidence=decision.confidence,
            expected_return=decision.expected_return,
            estimated_risk=decision.estimated_risk,
            stake=decision.recommended_stake,
            leverage=decision.recommended_leverage,
            symbol=decision.symbol,
            open_positions=len(self.state.open_trades),
            current_exposure=float(risk_state["exposure"]),
            daily_pnl=float(risk_state["daily_pnl"]),
            max_drawdown=float(risk_state["max_drawdown_pct"]),
            consecutive_losses=int(risk_state["consecutive_losses"]),
            pair_exposure=float(risk_state["pair_exposure"]),
            available_balance=float(self.state.balance),
            equity=float(risk_state["equity"]),
            stop_loss_pct=decision.recommended_stop_loss,
            take_profit_pct=decision.recommended_take_profit,
        )
        if not assessment.approved:
            return

        # Simulate market order with slippage
        mark = Decimal(str(candle[4]))
        fill_price = mark * (Decimal("1") + self.config.slippage_bps / Decimal("10000"))
        if decision.action == "GO_SHORT":
            fill_price = mark * (Decimal("1") - self.config.slippage_bps / Decimal("10000"))

        qty = (self.config.stake * self.config.leverage) / fill_price
        trade_id = f"bt-{len(self.state.trades) + len(self.state.open_trades) + 1}"
        side = "long" if decision.action == "GO_LONG" else "short"
        # The model returns fractional SL/TP distances; convert to absolute prices.
        sl_distance = Decimal(str(decision.recommended_stop_loss))
        tp_distance = Decimal(str(decision.recommended_take_profit))
        stop_loss = (
            fill_price * (Decimal("1") - sl_distance)
            if side == "long"
            else fill_price * (Decimal("1") + sl_distance)
        )
        take_profit = (
            fill_price * (Decimal("1") + tp_distance)
            if side == "long"
            else fill_price * (Decimal("1") - tp_distance)
        )
        self.state.open_trades[trade_id] = {
            "trade_id": trade_id,
            "symbol": symbol,
            "side": side,
            "entry_price": fill_price,
            "quantity": qty,
            "stake": self.config.stake,
            "leverage": self.config.leverage,
            "entry_ts": ts,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "fees": fill_price * qty * self.config.taker_fee,
        }
        self.state.balance -= self.state.open_trades[trade_id]["fees"]

    def _update_positions(
        self, ts: int, candle: list[float], symbol: str | None = None
    ) -> None:
        high, low, close = Decimal(str(candle[2])), Decimal(str(candle[3])), Decimal(str(candle[4]))
        symbol = symbol or self.config.symbol
        self._last_close[symbol] = close
        closed_ids: list[str] = []

        for trade_id, trade in self.state.open_trades.items():
            if trade["symbol"] != symbol:
                continue  # a BTC position is never stopped out by an ETH candle
            side = trade["side"]
            entry = trade["entry_price"]
            qty = trade["quantity"]
            sl = trade.get("stop_loss")
            tp = trade.get("take_profit")

            hit_sl = hit_tp = False
            if side == "long":
                if sl and low <= sl:
                    hit_sl = True
                if tp and high >= tp:
                    hit_tp = True
            else:
                if sl and high >= sl:
                    hit_sl = True
                if tp and low <= tp:
                    hit_tp = True

            # Conservative: if both SL and TP touched in same bar, assume SL hits first
            if hit_sl and hit_tp:
                hit_tp = False

            if hit_sl or hit_tp:
                exit_price = sl if hit_sl else tp
                if exit_price is None:  # unreachable: a hit implies the level exists
                    continue
                direction = 1 if side == "long" else -1
                exit_fee = fill_fee(exit_price, qty, self.config.taker_fee)
                gross = (exit_price - entry) * qty * direction
                net = trade_net(
                    entry,
                    exit_price,
                    qty,
                    direction=direction,
                    open_fee_share=trade["fees"],
                    close_fee=exit_fee,
                )
                trade["exit_price"] = exit_price
                trade["exit_ts"] = ts
                trade["gross_pnl"] = gross
                trade["net_pnl"] = net
                trade["exit_reason"] = "stop_loss" if hit_sl else "take_profit"
                self.state.balance += net + trade["fees"]
                self.state.trades.append(trade)
                closed_ids.append(trade_id)

        for tid in closed_ids:
            del self.state.open_trades[tid]

        # Per-bar funding on open notional (Tier B), position perspective:
        # a long pays a positive rate, a short receives it.
        if self.config.funding_rate:
            for trade in self.state.open_trades.values():
                if trade["symbol"] != symbol:
                    continue
                notional = trade["entry_price"] * trade["quantity"]
                funding = notional * self.config.funding_rate
                self.state.balance += -funding if trade["side"] == "long" else funding
                self._total_funding += funding if trade["side"] == "long" else -funding

        # Equity snapshot: each open trade marked at its own symbol's last close
        unrealized = Decimal("0")
        for trade in self.state.open_trades.values():
            mark = self._last_close.get(trade["symbol"], trade["entry_price"])
            if trade["side"] == "long":
                unrealized += (mark - trade["entry_price"]) * trade["quantity"]
            else:
                unrealized += (trade["entry_price"] - mark) * trade["quantity"]
        equity = self.state.balance + unrealized
        self.state.equity_curve.append((ts, equity))

    def _compute_metrics(self) -> BacktestMetrics:
        m = BacktestMetrics()
        returns: list[float] = []
        wins: list[float] = []
        losses: list[float] = []
        streaks = {"wins": 0, "losses": 0}
        max_streaks = {"wins": 0, "losses": 0}
        holding_bars: list[int] = []

        for trade in self.state.trades:
            m.total_trades += 1
            pnl = float(trade["net_pnl"])
            returns.append(pnl)
            if pnl > 0:
                m.winning_trades += 1
                m.gross_profit += Decimal(str(pnl))
                wins.append(pnl)
                streaks["wins"] += 1
                streaks["losses"] = 0
            else:
                m.losing_trades += 1
                m.gross_loss += Decimal(str(abs(pnl)))
                losses.append(pnl)
                streaks["losses"] += 1
                streaks["wins"] = 0
            max_streaks["wins"] = max(max_streaks["wins"], streaks["wins"])
            max_streaks["losses"] = max(max_streaks["losses"], streaks["losses"])
            holding_bars.append(int((trade["exit_ts"] - trade["entry_ts"]) / timeframe_to_ms(self.config.timeframe)))

        m.net_profit = m.gross_profit - m.gross_loss
        m.total_funding = self._total_funding
        m.win_rate = m.winning_trades / m.total_trades if m.total_trades else 0.0
        m.profit_factor = float(m.gross_profit / m.gross_loss) if m.gross_loss > 0 else 0.0
        m.avg_trade_return = sum(returns) / len(returns) if returns else 0.0
        m.avg_win = sum(wins) / len(wins) if wins else 0.0
        m.avg_loss = sum(losses) / len(losses) if losses else 0.0
        m.expectancy = m.avg_win * m.win_rate + m.avg_loss * (1 - m.win_rate)
        m.max_consecutive_wins = max_streaks["wins"]
        m.max_consecutive_losses = max_streaks["losses"]
        m.avg_holding_bars = sum(holding_bars) / len(holding_bars) if holding_bars else 0.0

        # Drawdown
        peak = self.config.initial_balance
        max_dd = Decimal("0")
        for _, equity in self.state.equity_curve:
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak * Decimal("100")
            if dd > max_dd:
                max_dd = dd
        m.max_drawdown_pct = float(max_dd)

        # Sharpe/Sortino/Calmar (simplified)
        import statistics
        if len(returns) > 1:
            m.sharpe = statistics.mean(returns) / (statistics.stdev(returns) + 1e-9)
            downside = [r for r in returns if r < 0]
            if len(downside) > 1:
                m.sortino = statistics.mean(returns) / (statistics.stdev(downside) + 1e-9)
        if m.max_drawdown_pct > 0:
            m.calmar = m.avg_trade_return / (m.max_drawdown_pct / 100.0)

        for side_name in ("long", "short"):
            side_trades = [t for t in self.state.trades if t["side"] == side_name]
            side_pnls = [float(t["net_pnl"]) for t in side_trades]
            side_wins = [p for p in side_pnls if p > 0]
            side_wins_count = len(side_wins)
            m_side = {
                "trades": len(side_trades),
                "wins": side_wins_count,
                "win_rate": side_wins_count / len(side_trades) if side_trades else 0.0,
                "net_pnl": sum(side_pnls),
                "avg_pnl": sum(side_pnls) / len(side_pnls) if side_pnls else 0.0,
            }
            if side_name == "long":
                m.long_performance = m_side
            else:
                m.short_performance = m_side

        return m


__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestState",
]