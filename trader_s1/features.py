"""Configurable, zero-leakage System 1 feature engineering pipeline (Spec §4.2).

Constructs point-in-time feature vectors from raw OHLCV arrays, rolling historical
performance stats, and (for open trades only) position-management telemetry.
Independent of Freqtrade.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

FEATURE_VERSION = "1.0.0"

MARKET_FEATURE_NAMES: list[str] = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "ema_fast_gap",
    "ema_slow_gap",
    "ema_trend_spread",
    "rsi_14",
    "bb_position",
    "bb_width",
    "atr_pct_14",
    "realized_vol_12",
    "high_low_range",
    "body_to_range",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "vol_zscore_20",
    "vol_ratio_5_20",
    "signed_vol_imbalance",
    "regime_trend_efficiency",
]

CONTEXT_FEATURE_NAMES: list[str] = [
    "timeframe_mins",
    "prior_global_win_rate",
    "prior_pair_win_rate",
    "prior_long_win_rate",
    "prior_short_win_rate",
    "prior_avg_profit",
    "prior_profit_factor",
    "prior_recent_drawdown",
    "prior_consecutive_losses",
    "prior_trade_freq_24h",
    "prior_avg_slippage_bps",
    "active_pairlocks",
]

ENTRY_FEATURE_NAMES: list[str] = MARKET_FEATURE_NAMES + CONTEXT_FEATURE_NAMES

POSITION_ONLY_FEATURE_NAMES: list[str] = [
    "is_short",
    "unrealized_pnl_pct",
    "mfe_pct",
    "mae_pct",
    "mfe_giveback_pct",
    "elapsed_minutes",
    "elapsed_bars",
    "dist_to_stop_pct",
    "leverage",
    "entry_slippage_bps",
    "partial_fill_ratio",
]

POSITION_FEATURE_NAMES: list[str] = ENTRY_FEATURE_NAMES + POSITION_ONLY_FEATURE_NAMES


@dataclass
class FeatureConfig:
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 14
    bb_period: int = 20
    atr_period: int = 14
    vol_window: int = 20


def _ema(arr: np.ndarray, span: int) -> float:
    if len(arr) == 0:
        return 0.0
    alpha = 2.0 / (span + 1.0)
    val = float(arr[0])
    for x in arr[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


def _rsi(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < 3:
        return 50.0
    diffs = np.diff(closes[-(period + 1) :])
    gains = np.maximum(diffs, 0.0)
    losses = np.maximum(-diffs, 0.0)
    avg_gain = float(np.mean(gains)) if len(gains) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    if avg_loss < 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def filter_closed_bars(
    ohlcv: Sequence[Sequence[float]],
    timeframe_mins: int,
    now_ms: int | None = None,
) -> list[list[float]]:
    """Drop any currently forming candle (`open_ms + tf_ms > now_ms`) to prevent live lookahead/flicker."""
    if not ohlcv:
        return []
    if now_ms is None:
        import time

        now_ms = int(time.time() * 1000)
    bar_ms = int(timeframe_mins) * 60_000
    closed = [[float(x) for x in row[:6]] for row in ohlcv if float(row[0]) + bar_ms <= now_ms]
    # Fallback to all-but-last if clock skew leaves list empty
    return closed if closed else [[float(x) for x in row[:6]] for row in ohlcv[:-1]] or [[float(x) for x in ohlcv[0][:6]]]


def entry_range_pct_from_candles(
    ohlcv: Sequence[Sequence[float]],
    timeframe_mins: float,
    now_ms: int | None = None,
) -> float:
    """Point-in-time open range pct: ``(high - low) / open`` of the last CLOSED bar.

    Zero-leakage by construction: ``filter_closed_bars`` drops the forming
    candle, so the value is knowable at decision time (unlike the whole-hold
    ``max_rate``/``min_rate`` excursion, which was falsified as lookahead
    leakage in `rosolver_study/candle_height_expret_gate/reports/REBUTTAL.md`).
    Returns 0.0 when no closed bar is available.
    """
    closed = filter_closed_bars(ohlcv, int(max(float(timeframe_mins), 1.0)), now_ms=now_ms)
    if not closed:
        return 0.0
    last = closed[-1]
    open_px = float(last[1])
    if not np.isfinite(open_px) or open_px <= 0.0:
        return 0.0
    value = (float(last[2]) - float(last[3])) / open_px
    return float(value) if np.isfinite(value) and value > 0.0 else 0.0


def resample_ohlcv(
    ohlcv_1m: Sequence[Sequence[float]],
    target_mins: int = 15,
    now_ms: int | None = None,
) -> list[list[float]]:
    """Aggregate closed 1m candles into closed `target_mins` (e.g. 15m) bars for fast 1m-loop polling."""
    closed_1m = filter_closed_bars(ohlcv_1m, timeframe_mins=1, now_ms=now_ms)
    if not closed_1m:
        return []
    bucket_ms = int(target_mins) * 60_000
    buckets: dict[int, list[list[float]]] = {}
    for row in closed_1m:
        b_open = (int(row[0]) // bucket_ms) * bucket_ms
        buckets.setdefault(b_open, []).append(row)

    if now_ms is None:
        import time

        now_ms = int(time.time() * 1000)

    out: list[list[float]] = []
    for b_open in sorted(buckets.keys()):
        if b_open + bucket_ms > now_ms:
            continue  # skip incomplete higher-TF bucket
        grp = buckets[b_open]
        out.append(
            [
                float(b_open),
                grp[0][1],
                max(r[2] for r in grp),
                min(r[3] for r in grp),
                grp[-1][4],
                sum(r[5] for r in grp),
            ]
        )
    return out


def compute_market_features(
    ohlcv: Sequence[Sequence[float]],
    cfg: FeatureConfig | None = None,
) -> dict[str, float]:
    """Compute market features from OHLCV rows `[[ts, open, high, low, close, vol], ...]`.

    Uses ONLY the provided slice (caller must slice `<= decision_timestamp`).
    Safe on short series (gracefully degrades without NaNs).
    """
    cfg = cfg or FeatureConfig()
    if not ohlcv:
        return {k: 0.0 for k in MARKET_FEATURE_NAMES}

    arr = np.asarray(ohlcv, dtype=np.float64)
    opens = arr[:, 1]
    highs = arr[:, 2]
    lows = arr[:, 3]
    closes = arr[:, 4]
    vols = arr[:, 5]

    last_c = max(float(closes[-1]), 1e-12)
    last_o = float(opens[-1])
    last_h = float(highs[-1])
    last_l = float(lows[-1])

    def _ret(k: int) -> float:
        if len(closes) <= k:
            base = float(closes[0])
        else:
            base = float(closes[-1 - k])
        return (last_c - base) / max(base, 1e-12)

    ret_1 = _ret(1)
    ret_3 = _ret(3)
    ret_6 = _ret(6)
    ret_12 = _ret(12)
    ret_24 = _ret(24)

    ema_f = _ema(closes[-max(cfg.ema_fast * 3, 10) :], cfg.ema_fast)
    ema_s = _ema(closes[-max(cfg.ema_slow * 3, 25) :], cfg.ema_slow)
    ema_fast_gap = (last_c - ema_f) / last_c
    ema_slow_gap = (last_c - ema_s) / last_c
    ema_trend_spread = (ema_f - ema_s) / last_c

    rsi_val = (_rsi(closes, cfg.rsi_period) - 50.0) / 50.0  # scaled [-1, 1]

    bb_slice = closes[-cfg.bb_period :]
    bb_mean = float(np.mean(bb_slice))
    bb_std = float(np.std(bb_slice))
    bb_width = (4.0 * bb_std) / max(bb_mean, 1e-12)
    bb_pos = (last_c - bb_mean) / (2.0 * bb_std + 1e-12)
    bb_pos = float(np.clip(bb_pos, -3.0, 3.0))

    # ATR %
    if len(closes) >= 2:
        n_atr = min(cfg.atr_period, len(closes) - 1)
        prev_c = closes[-n_atr - 1 : -1]
        cur_h = highs[-n_atr:]
        cur_l = lows[-n_atr:]
        tr = np.maximum(cur_h - cur_l, np.maximum(np.abs(cur_h - prev_c), np.abs(cur_l - prev_c)))
        atr_pct = float(np.mean(tr)) / last_c
    else:
        atr_pct = (last_h - last_l) / last_c

    # Realized volatility over 12 bars
    if len(closes) >= 4:
        sub = closes[-min(13, len(closes)) :]
        bar_rets = np.diff(sub) / np.maximum(sub[:-1], 1e-12)
        realized_vol = float(np.std(bar_rets))
    else:
        realized_vol = abs(ret_1)

    bar_range = max(last_h - last_l, 1e-12)
    hl_range = (last_h - last_l) / last_c
    body_to_range = (last_c - last_o) / bar_range
    upper_wick = (last_h - max(last_o, last_c)) / bar_range
    lower_wick = (min(last_o, last_c) - last_l) / bar_range

    # Volume features
    v_slice = vols[-cfg.vol_window :]
    v_mean = float(np.mean(v_slice))
    v_std = float(np.std(v_slice))
    vol_z = float(np.clip((float(vols[-1]) - v_mean) / (v_std + 1e-9), -4.0, 4.0))
    v5 = float(np.mean(vols[-min(5, len(vols)) :]))
    vol_ratio = (v5 / max(v_mean, 1e-9)) - 1.0
    vol_ratio = float(np.clip(vol_ratio, -2.0, 5.0))

    # Signed volume imbalance over last 6 bars
    sub_n = min(6, len(closes))
    signs = np.sign(closes[-sub_n:] - opens[-sub_n:])
    v_sub = vols[-sub_n:]
    v_sum = float(np.sum(v_sub))
    signed_imb = float(np.sum(signs * v_sub)) / max(v_sum, 1e-9)

    # Kaufman efficiency ratio (trend vs chop)
    eff_denom = realized_vol * np.sqrt(min(12, max(1, len(closes) - 1))) + 1e-9
    efficiency = float(np.clip(abs(ret_12) / eff_denom, 0.0, 3.0))

    feats = {
        "ret_1": ret_1,
        "ret_3": ret_3,
        "ret_6": ret_6,
        "ret_12": ret_12,
        "ret_24": ret_24,
        "ema_fast_gap": ema_fast_gap,
        "ema_slow_gap": ema_slow_gap,
        "ema_trend_spread": ema_trend_spread,
        "rsi_14": rsi_val,
        "bb_position": bb_pos,
        "bb_width": bb_width,
        "atr_pct_14": atr_pct,
        "realized_vol_12": realized_vol,
        "high_low_range": hl_range,
        "body_to_range": body_to_range,
        "upper_wick_ratio": upper_wick,
        "lower_wick_ratio": lower_wick,
        "vol_zscore_20": vol_z,
        "vol_ratio_5_20": vol_ratio,
        "signed_vol_imbalance": signed_imb,
        "regime_trend_efficiency": efficiency,
    }
    return {k: (0.0 if not np.isfinite(v) else float(v)) for k, v in feats.items()}


def default_context_features(timeframe_mins: float = 15.0) -> dict[str, float]:
    """Neutral prior context when cold-starting on a new account/pair."""
    return {
        "timeframe_mins": float(timeframe_mins),
        "prior_global_win_rate": 0.45,
        "prior_pair_win_rate": 0.45,
        "prior_long_win_rate": 0.45,
        "prior_short_win_rate": 0.45,
        "prior_avg_profit": 0.0,
        "prior_profit_factor": 1.0,
        "prior_recent_drawdown": 0.0,
        "prior_consecutive_losses": 0.0,
        "prior_trade_freq_24h": 0.0,
        "prior_avg_slippage_bps": 2.0,
        "active_pairlocks": 0.0,
    }


def build_entry_vector(
    ohlcv: Sequence[Sequence[float]],
    context: dict[str, Any] | None = None,
    cfg: FeatureConfig | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return `(vector, feature_dict)` ordered by `ENTRY_FEATURE_NAMES`."""
    mkt = compute_market_features(ohlcv, cfg)
    ctx = default_context_features()
    if context:
        for k in CONTEXT_FEATURE_NAMES:
            if k in context and context[k] is not None:
                val = float(context[k])
                ctx[k] = val if np.isfinite(val) else ctx[k]
    merged = {**mkt, **ctx}
    vec = np.array([merged[k] for k in ENTRY_FEATURE_NAMES], dtype=np.float64)
    return vec, merged


def build_position_vector(
    ohlcv: Sequence[Sequence[float]],
    position_state: dict[str, Any],
    context: dict[str, Any] | None = None,
    cfg: FeatureConfig | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return `(vector, feature_dict)` ordered by `POSITION_FEATURE_NAMES`."""
    _, entry_dict = build_entry_vector(ohlcv, context, cfg)
    pos_defaults = {
        "is_short": 0.0,
        "unrealized_pnl_pct": 0.0,
        "mfe_pct": 0.0,
        "mae_pct": 0.0,
        "mfe_giveback_pct": 0.0,
        "elapsed_minutes": 0.0,
        "elapsed_bars": 0.0,
        "dist_to_stop_pct": 0.02,
        "leverage": 1.0,
        "entry_slippage_bps": 0.0,
        "partial_fill_ratio": 1.0,
    }
    for k in POSITION_ONLY_FEATURE_NAMES:
        if k in position_state and position_state[k] is not None:
            val = float(position_state[k])
            if np.isfinite(val):
                pos_defaults[k] = val
    merged = {**entry_dict, **pos_defaults}
    vec = np.array([merged[k] for k in POSITION_FEATURE_NAMES], dtype=np.float64)
    return vec, merged
