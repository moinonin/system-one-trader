"""Feature construction with point-in-time enforcement (Spec §4.2).

This module is the single platform bridge to the calibrated ``trader_s1``
feature primitives. The platform owns the schema; the implementation is reused
so live and backtest feature generation are identical by construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from system1.features.schema import FEATURE_VERSION, SCHEMA, FeatureSchemaMismatch
from system1.features.validation import FeatureValidationError, validate_feature_vector
from system1.market_data.timeframes import timeframe_to_ms

# ``prior_avg_slippage_bps`` has no persisted per-trade source in the platform DB.
# The shipped artifact was trained on execution data whose mean is ~0.133 bps;
# using the old 2.0 bps cold-start default put this feature +4.37σ out of
# distribution. Keep the calibrated value as the neutral default.
_TRAINING_DEFAULT_SLIPPAGE_BPS = 0.133


@dataclass
class FeatureVector:
    names: list[str]
    values: list[float]
    mapping: dict[str, float]
    version: str = FEATURE_VERSION


class FeatureBuilder:
    def __init__(self, feature_version: str = FEATURE_VERSION) -> None:
        SCHEMA.assert_version(feature_version)
        self.feature_version = feature_version

    @staticmethod
    def _point_in_time(
        ohlcv: Sequence[Sequence[float]],
        decision_ts: int | None,
        timeframe: str = "15m",
    ) -> list[list[float]]:
        rows = [[float(v) for v in row[:6]] for row in ohlcv]
        if decision_ts is not None:
            # A bar is only usable once it has fully closed: open_ts + tf_ms <= decision_ts.
            tf_ms = timeframe_to_ms(timeframe)
            rows = [row for row in rows if int(row[0]) + tf_ms <= int(decision_ts)]
        return sorted(rows, key=lambda r: r[0])

    def build_entry(
        self,
        ohlcv: Sequence[Sequence[float]],
        *,
        context: dict[str, Any] | None = None,
        decision_ts: int | None = None,
        timeframe: str = "15m",
    ) -> FeatureVector:
        from trader_s1.features import build_entry_vector

        rows = self._point_in_time(ohlcv, decision_ts, timeframe)
        if len(rows) < 25:
            raise FeatureValidationError(
                f"insufficient history for entry features: {len(rows)} bars (need >=25)"
            )
        vector, mapping = build_entry_vector(rows, context or {})
        names = list(SCHEMA.entry_features)
        values = [float(v) for v in vector]
        validate_feature_vector(values, names)
        return FeatureVector(names=names, values=values, mapping=dict(mapping))

    def build_position(
        self,
        ohlcv: Sequence[Sequence[float]],
        *,
        position_state: dict[str, Any],
        context: dict[str, Any] | None = None,
        decision_ts: int | None = None,
        timeframe: str = "15m",
    ) -> FeatureVector:
        from trader_s1.features import build_position_vector

        rows = self._point_in_time(ohlcv, decision_ts, timeframe)
        if len(rows) < 25:
            raise FeatureValidationError(
                f"insufficient history for position features: {len(rows)} bars (need >=25)"
            )
        vector, mapping = build_position_vector(rows, position_state, context or {})
        names = list(SCHEMA.position_features)
        values = [float(v) for v in vector]
        validate_feature_vector(values, names)
        return FeatureVector(names=names, values=values, mapping=dict(mapping))


def _as_utc(value: Any) -> datetime | None:
    """Normalise SQLite's naive datetimes and aware datetimes to UTC."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def context_from_history(
    trades: Sequence[Any],
    *,
    decision_ts: Any = None,
    active_pairlocks: int | None = None,
    symbol: str | None = None,
) -> dict[str, float]:
    """Build historical-performance context using only completed trades.

    All comparisons are timezone-normalised because SQLite returns naive
    datetimes while the loop supplies aware ones.

    Matches training-time ``_rolling_context`` semantics:
    - Uses fractional returns (``realized_profit / stake_amount`` when available)
      rather than raw currency PnL.
    - Falls back to ``prior_global_win_rate`` when a directional or per-pair
      subset has fewer than 3 closed trades, preventing a cold-start ``0.0``
      win-rate feedback lock-in against whichever side has not traded yet.
    - Clips ``prior_profit_factor`` to ``[0.2, 4.0]`` and computes cumulative
      fractional return drawdown over the last 30 closed trades.
    """
    from trader_s1.features import default_context_features

    context = default_context_features()
    context["prior_avg_slippage_bps"] = _TRAINING_DEFAULT_SLIPPAGE_BPS
    if active_pairlocks is not None:
        context["active_pairlocks"] = float(active_pairlocks)
    as_of = _as_utc(decision_ts)
    closed = [t for t in trades if not t.is_open]
    if as_of is not None:
        closed = [
            t
            for t in closed
            if (closed_at := _as_utc(t.close_date)) is not None and closed_at <= as_of
        ]
    closed.sort(key=lambda t: _as_utc(t.close_date) or _as_utc(t.open_date) or datetime.min.replace(tzinfo=timezone.utc))
    if not closed:
        return context

    def _frac_return(trade: Any) -> float:
        pnl = float(trade.realized_profit or 0.0)
        stake = float(getattr(trade, "stake_amount", 0.0) or 0.0)
        return pnl / stake if stake > 0.0 else pnl

    recent_window = closed[-120:]
    rets = [_frac_return(t) for t in recent_window]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    global_wr = len(wins) / len(recent_window)
    context["prior_global_win_rate"] = global_wr

    if symbol is not None:
        pair_trades = [t for t in closed if getattr(t, "symbol", None) == symbol][-30:]
        context["prior_pair_win_rate"] = (
            sum(1 for t in pair_trades if (t.realized_profit or 0) > 0) / len(pair_trades)
            if len(pair_trades) >= 3
            else global_wr
        )
    else:
        context["prior_pair_win_rate"] = global_wr

    long_trades = [t for t in recent_window if t.side == "long"]
    short_trades = [t for t in recent_window if t.side == "short"]

    def _win_rate(subset: list[Any]) -> float:
        if len(subset) < 3:
            return global_wr
        return sum(1 for t in subset if (t.realized_profit or 0) > 0) / len(subset)

    context["prior_long_win_rate"] = _win_rate(long_trades)
    context["prior_short_win_rate"] = _win_rate(short_trades)
    context["prior_avg_profit"] = sum(rets) / len(rets)
    context["prior_profit_factor"] = min(4.0, max(0.2, gross_win / max(gross_loss, 1e-4)))

    # Recent drawdown from cumulative fractional returns (last 30 closed trades).
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in rets[-30:]:
        cum += r
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    context["prior_recent_drawdown"] = max_dd

    streak = 0
    for r in reversed(rets):
        if r <= 0:
            streak += 1
        else:
            break
    context["prior_consecutive_losses"] = float(min(streak, 12))

    reference = as_of or _as_utc(closed[-1].close_date)
    if reference is not None:
        recent = [
            t
            for t in recent_window
            if (closed_at := _as_utc(t.close_date)) is not None
            and 0 <= (reference - closed_at).total_seconds() <= 86_400
        ]
        context["prior_trade_freq_24h"] = float(len(recent))
    return context


__all__ = [
    "FeatureBuilder",
    "FeatureSchemaMismatch",
    "FeatureValidationError",
    "FeatureVector",
    "_TRAINING_DEFAULT_SLIPPAGE_BPS",
    "context_from_history",
]
