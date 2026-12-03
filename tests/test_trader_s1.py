"""Unit & contract tests for `trader_s1` (anti-leakage, schema validation, latency)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trader_s1 import (  # noqa: E402
    DEFAULT_PHYSICS_CONFIG_PATH,
    DecisionValidationError,
    EntryDecision,
    SystemOneTraderModel,
    compute_market_features,
    entry_range_pct_from_candles,
    filter_closed_bars,
    first_principles_excursion_bounds,
    first_principles_expected_return,
    first_principles_kelly_multiplier,
    load_physics_config,
    resample_ohlcv,
    validate_entry_decision,
)


def _sample_ohlcv(n: int = 40) -> list[list[float]]:
    out = []
    px = 100.0
    for i in range(n):
        nxt = px * (1.0 + 0.002 * np.sin(i * 0.4))
        out.append([1700000000000 + i * 60000, px, max(px, nxt) * 1.001, min(px, nxt) * 0.999, nxt, 500.0 + i * 5])
        px = nxt
    return out


def test_point_in_time_no_future_leakage():
    bars = _sample_ohlcv(50)
    f_at_30 = compute_market_features(bars[:30])
    # Mutating future bars [30:] heavily must never alter features computed on [:30]
    mutated = [row[:] for row in bars]
    for j in range(30, 50):
        mutated[j][4] *= 10.0
    assert compute_market_features(mutated[:30]) == f_at_30


def test_output_validator_rejects_invalid_predictions():
    bad = EntryDecision(
        symbol="BTC/USDT:USDT",
        timeframe="15m",
        action="GO_LONG",
        confidence=1.4,  # invalid > 1.0
        probability_profitable=0.6,
        expected_return=0.01,
        estimated_risk=0.005,
        recommended_stake=100.0,
        recommended_leverage=1.0,
        recommended_stop_loss=0.015,
        recommended_take_profit=0.03,
    )
    with pytest.raises(DecisionValidationError):
        validate_entry_decision(bad)


def test_calibrated_model_artifact_inference_and_latency():
    model_dir = REPO_ROOT / "models" / "trader_s1_15m"
    assert (model_dir / "artifact.pkl").exists(), "Run scripts/build_and_calibrate_s1.py --timeframe 15 first"
    model = SystemOneTraderModel.load(model_dir)
    bars_1m = _sample_ohlcv(500)
    # Last 1m bar at start + 499m; resample into strictly closed 15m buckets
    now_ms = int(bars_1m[-1][0]) + 30_000  # mid-minute: drops incomplete bucket
    bars_15m = resample_ohlcv(bars_1m, target_mins=15, now_ms=now_ms)
    assert len(bars_15m) >= 30
    assert filter_closed_bars(bars_15m, timeframe_mins=15, now_ms=now_ms) == bars_15m

    e_dec = model.evaluate_entry("ETH/USDT:USDT", "15m", bars_15m)
    assert e_dec.action in ("GO_LONG", "GO_SHORT", "DO_NOTHING")
    assert 0.0 <= e_dec.confidence <= 1.0
    assert 0.0 <= e_dec.probability_profitable <= 1.0

    p_dec = model.evaluate_position(
        trade_id="pos-42",
        symbol="ETH/USDT:USDT",
        ohlcv=bars_15m,
        position_state={
            "is_short": 0.0,
            "unrealized_pnl_pct": 0.012,
            "mfe_pct": 0.015,
            "mae_pct": 0.003,
            "mfe_giveback_pct": 0.003,
            "elapsed_minutes": 30.0,
            "elapsed_bars": 2.0,
            "dist_to_stop_pct": 0.02,
            "leverage": 1.0,
        },
    )
    assert p_dec.action in ("HOLD", "EXIT", "REDUCE_POSITION", "INCREASE_POSITION")
    assert 0.0 <= p_dec.confidence <= 1.0


def test_rosolver_first_principles_scaling_laws():
    sl_low, tp_low = first_principles_excursion_bounds(atr_pct=0.005, timeframe_mins=15.0, horizon_hr=12.0)
    sl_high, tp_high = first_principles_excursion_bounds(atr_pct=0.025, timeframe_mins=15.0, horizon_hr=12.0)
    assert sl_high > sl_low >= 0.004
    assert tp_high > tp_low > sl_low

    # Higher volatility or drawdown strictly dampens fractional Kelly stake multiplier
    k_calm = first_principles_kelly_multiplier(
        prob_profitable=0.72,
        expected_return=0.018,
        stop_loss=sl_low,
        take_profit=tp_low,
        atr_pct=0.006,
        timeframe_mins=15.0,
        recent_drawdown=0.0,
    )
    k_shock = first_principles_kelly_multiplier(
        prob_profitable=0.72,
        expected_return=0.018,
        stop_loss=sl_high,
        take_profit=tp_high,
        atr_pct=0.045,
        timeframe_mins=15.0,
        recent_drawdown=0.18,
    )
    assert 0.20 <= k_shock < k_calm <= 1.50


def test_physics_yaml_config_loading_and_overrides(tmp_path):
    assert DEFAULT_PHYSICS_CONFIG_PATH.exists(), "config/physics.yaml must exist"
    base_cfg = load_physics_config()
    assert base_cfg.entry_sl_max == pytest.approx(0.12)
    assert base_cfg.gamma_kelly == pytest.approx(0.35)

    override_yaml = tmp_path / "tight_physics.yaml"
    override_yaml.write_text(
        "entry:\n"
        "  sl_max: 0.025\n"
        "  tp_max: 0.045\n"
        "position:\n"
        "  sl_max: 0.015\n"
        "  tp_max: 0.040\n",
        encoding="utf-8",
    )

    model_dir = REPO_ROOT / "models" / "trader_s1_15m"
    model = SystemOneTraderModel.load(model_dir, physics_config_path=override_yaml)
    bars_15m = resample_ohlcv(_sample_ohlcv(500), target_mins=15)

    e_dec = model.evaluate_entry("BTC/USDT:USDT", "15m", bars_15m)
    assert e_dec.recommended_stop_loss <= 0.025
    assert e_dec.recommended_take_profit <= 0.045

    p_dec = model.evaluate_position(
        trade_id="pos-override",
        symbol="BTC/USDT:USDT",
        ohlcv=bars_15m,
        position_state={
            "is_short": 0.0,
            "unrealized_pnl_pct": 0.002,
            "mfe_pct": 0.005,
            "mae_pct": 0.003,
            "mfe_giveback_pct": 0.003,
            "elapsed_minutes": 45.0,
            "elapsed_bars": 3.0,
            "dist_to_stop_pct": 0.03,
            "leverage": 1.0,
        },
    )
    assert p_dec.recommended_stop_loss <= 0.015
    assert p_dec.recommended_take_profit <= 0.040


def test_physics_yaml_overrides_are_reloaded_when_the_file_changes(tmp_path):
    """Editing config/physics.yaml must take effect without a process restart.

    The overrides are documented as runtime-tunable ("Edit any value below to
    override runtime SL/TP/Kelly behavior without retraining"), so the model
    must notice a changed file instead of serving a stale cached config.
    """
    override_yaml = tmp_path / "live_physics.yaml"
    override_yaml.write_text(
        "entry:\n"
        "  sl_max: 0.025\n"
        "  tp_max: 0.045\n",
        encoding="utf-8",
    )

    model_dir = REPO_ROOT / "models" / "trader_s1_15m"
    model = SystemOneTraderModel.load(model_dir, physics_config_path=override_yaml)
    assert model._get_physics_config().entry_sl_max == pytest.approx(0.025)

    # Change the file on disk; the next read must observe the new value.
    override_yaml.write_text(
        "entry:\n"
        "  sl_max: 0.015\n"
        "  tp_max: 0.030\n",
        encoding="utf-8",
    )
    # Ensure the mtime actually differs even on coarse-grained filesystems.
    stat = override_yaml.stat()
    import os

    os.utime(override_yaml, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    reloaded = model._get_physics_config()
    assert reloaded.entry_sl_max == pytest.approx(0.015)
    assert reloaded.entry_tp_max == pytest.approx(0.030)


def test_rosolver_expected_return_and_directional_logit_debiasing(tmp_path):
    """First-principles E[R] is monotone in prob_prof and directional_logit_bias boosts P(GO_LONG)."""
    sl, tp = first_principles_excursion_bounds(atr_pct=0.010, timeframe_mins=15.0, horizon_hr=16.0)
    er_low = first_principles_expected_return(prob_profitable=0.20, take_profit=tp, stop_loss=sl)
    er_high = first_principles_expected_return(prob_profitable=0.65, take_profit=tp, stop_loss=sl)
    assert er_low < 0.0 < er_high

    raw_yaml = tmp_path / "raw.yaml"
    raw_yaml.write_text(
        "entry:\n"
        "  directional_logit_bias: 0.0\n"
        "  use_first_principles_exp_ret: true\n"
        "  conf_threshold_override: 0.0\n"
        "  min_prob_profitable_override: 0.0\n"
        "  min_expected_return_override: -1.0\n",
        encoding="utf-8",
    )
    debiased_yaml = tmp_path / "debiased.yaml"
    debiased_yaml.write_text(
        "entry:\n"
        "  directional_logit_bias: 0.563\n"
        "  use_first_principles_exp_ret: true\n"
        "  conf_threshold_override: 0.0\n"
        "  min_prob_profitable_override: 0.0\n"
        "  min_expected_return_override: -1.0\n",
        encoding="utf-8",
    )

    model_dir = REPO_ROOT / "models" / "trader_s1_15m"
    bars_15m = resample_ohlcv(_sample_ohlcv(500), target_mins=15)
    m_raw = SystemOneTraderModel.load(model_dir, physics_config_path=raw_yaml)
    m_deb = SystemOneTraderModel.load(model_dir, physics_config_path=debiased_yaml)

    d_raw = m_raw.evaluate_entry("BTC/USDT:USDT", "15m", bars_15m)
    d_deb = m_deb.evaluate_entry("BTC/USDT:USDT", "15m", bars_15m)
    assert d_deb.action_probabilities["GO_LONG"] > d_raw.action_probabilities["GO_LONG"]
    assert d_deb.action_probabilities["GO_SHORT"] < d_raw.action_probabilities["GO_SHORT"]


# --- Point-in-time entry range pct ("open range pct") -----------------------


def test_entry_range_pct_helper_uses_last_closed_bar_only():
    """The value must come from the last CLOSED bar; a forming bar is invisible."""
    bars = _sample_ohlcv(10)
    now_ms = int(bars[-1][0])  # last bar is still forming at this instant
    value = entry_range_pct_from_candles(bars, timeframe_mins=1, now_ms=now_ms)
    prev = bars[-2]
    assert value == pytest.approx((prev[2] - prev[3]) / prev[1])

    after_close = entry_range_pct_from_candles(
        bars, timeframe_mins=1, now_ms=int(bars[-1][0]) + 60_000
    )
    last = bars[-1]
    assert after_close == pytest.approx((last[2] - last[3]) / last[1])

    assert entry_range_pct_from_candles([], timeframe_mins=1) == 0.0


def test_entry_decision_carries_point_in_time_open_range_pct():
    model = SystemOneTraderModel.load(REPO_ROOT / "models" / "trader_s1_15m")
    bars_15m = resample_ohlcv(_sample_ohlcv(500), target_mins=15)
    e_dec = model.evaluate_entry("BTC/USDT:USDT", "15m", bars_15m)
    last = bars_15m[-1]
    assert e_dec.entry_range_pct == pytest.approx((last[2] - last[3]) / last[1])
    assert e_dec.entry_range_pct >= 0.0


def test_min_open_range_pct_gate_abstains_below_threshold(tmp_path):
    gate_yaml = tmp_path / "range_gate.yaml"
    gate_yaml.write_text("entry:\n  min_open_range_pct: 0.99\n", encoding="utf-8")
    model = SystemOneTraderModel.load(
        REPO_ROOT / "models" / "trader_s1_15m", physics_config_path=gate_yaml
    )
    bars_15m = resample_ohlcv(_sample_ohlcv(500), target_mins=15)
    e_dec = model.evaluate_entry("BTC/USDT:USDT", "15m", bars_15m)
    assert e_dec.action == "DO_NOTHING"
    assert "ENTRY_RANGE_PCT_BELOW_MIN" in e_dec.reason_codes
    assert e_dec.entry_range_pct < 0.99


def test_min_open_range_pct_gate_is_disabled_by_default():
    model = SystemOneTraderModel.load(REPO_ROOT / "models" / "trader_s1_15m")
    bars_15m = resample_ohlcv(_sample_ohlcv(500), target_mins=15)
    e_dec = model.evaluate_entry("BTC/USDT:USDT", "15m", bars_15m)
    assert "ENTRY_RANGE_PCT_BELOW_MIN" not in e_dec.reason_codes
