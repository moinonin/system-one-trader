"""First-principles dimensionless excursion & fractional Kelly laws (`rosolver` v0.2.0).

Derived, dimensionally verified (`Passed`), scale-audited (`Supported`), and calibrated via
Huber M-estimation on `n=850` Binance + Bybit futures trades (`rosolver_study`, project
`e1785df5264b`), with 60-day (`1440 hr`) stiff/non-stiff ODE cross-verification (`DOP853`
vs `Radau`, 12-digit agreement).

Runtime overrides are loaded from `config/physics.yaml` (or the path in
`TRADER_S1_PHYSICS_CONFIG`).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_PHYSICS_CONFIG_PATH: Path = REPO_ROOT / "config" / "physics.yaml"

# Huber M-estimator calibrated defaults (`calibration_008`, `calibration_009`, `calibration_004`)
C_MAE_DIFF: float = 0.7920871924406706
C_MAE_FEE: float = 12.984062935583221
C_MAE_SAT: float = 0.02262244119109869
K_MAE_TAU: float = 10.0

C_MFE_DIFF: float = 2.008411535144891
C_MFE_FEE: float = 14.559163993386209
C_MFE_SAT: float = 0.07574548287374
K_MFE_TAU: float = 1.0230631083653805

# Coupled Merton-Kelly ODE defaults (`ode_simulation_010` / `ode_simulation_011`)
GAMMA_KELLY: float = 0.35
SIGMA_EQ_HR: float = 0.042
# Huber-calibrated first-principles expected return payout coefficients
# (`rosolver_calibrate`, n=718 train+val trades, R^2=0.4055, cond=1.251):
#   E[R] = c_tp * p_prof * G_tp - c_sl * (1 - p_prof) * S_sl - f_rt
C_EXP_TP: float = 1.671056892943262
C_EXP_SL: float = 1.214312922790279
# Actual paper/live round-trip execution cost from ``config/default.yaml``:
#   paper.taker_fee    = 0.00055  (5.5 bps per side)
#   paper.slippage_bps = 2       (2 bps per side)
#   => 2 * (5.5 + 2) = 15 bps = 0.0015
# The previous 0.0012 (12 bps) assumption understated the real cost and made
# the model's expected-return estimate optimistic relative to live execution.
ROUND_TRIP_FEE_PCT: float = 0.0015


@dataclass(frozen=True)
class PhysicsConfig:
    """Overridable first-principles risk, excursion, and fractional Kelly parameters."""

    # Excursion / Huber constants
    c_mae_diff: float = C_MAE_DIFF
    c_mae_fee: float = C_MAE_FEE
    c_mae_sat: float = C_MAE_SAT
    k_mae_tau: float = K_MAE_TAU

    c_mfe_diff: float = C_MFE_DIFF
    c_mfe_fee: float = C_MFE_FEE
    c_mfe_sat: float = C_MFE_SAT
    k_mfe_tau: float = K_MFE_TAU

    sl_diff_weight: float = 0.65
    sl_sat_weight: float = 0.35
    tp_diff_weight: float = 0.55
    tp_sat_weight: float = 0.45
    tp_rr_floor_factor: float = 0.65
    round_trip_fee_pct: float = ROUND_TRIP_FEE_PCT

    # Entry policy bounds
    entry_horizon_hr: float = 16.0
    entry_est_risk_multiplier: float = 1.10
    entry_exp_ret_tp_multiplier: float = 1.60
    entry_min_tp_sl_ratio: float = 1.40
    entry_sl_min: float = 0.004
    entry_sl_max: float = 0.12
    entry_tp_min: float = 0.006
    entry_tp_max: float = 0.25
    entry_conf_threshold_override: float | None = None
    entry_min_prob_profitable_override: float | None = None
    entry_min_expected_return_override: float | None = None
    # Bayes directional prior adjustment (adds +delta/2 to GO_LONG logit, -delta/2 to GO_SHORT logit)
    entry_directional_logit_bias: float = 0.0
    # Use direction-symmetric rosolver first-principles E[R] law instead of biased signed_move regressor
    entry_use_first_principles_exp_ret: bool = False
    entry_exp_ret_c_tp: float = C_EXP_TP
    entry_exp_ret_c_sl: float = C_EXP_SL
    # Point-in-time entry-bar gate: (high - low) / open of the last CLOSED bar.
    # 0.0 disables the gate. The whole-hold max/min_rate variant of this feature
    # was falsified as lookahead leakage (rosolver_study REBUTTAL, 2026-12-03);
    # no threshold is walk-forward validated yet, so the default stays 0.0.
    entry_min_open_range_pct: float = 0.0

    # Position management bounds
    pos_base_horizon_hr: float = 18.0
    pos_elapsed_decay_rate: float = 0.50
    pos_min_horizon_hr: float = 2.0
    pos_profit_trail_threshold: float = 0.015
    pos_profit_trail_sl_factor: float = 0.75
    pos_profit_trail_sl_min: float = 0.003
    pos_profit_trail_sl_max: float = 0.08
    pos_cur_stop_decay: float = 0.90
    pos_sl_min: float = 0.004
    pos_sl_max: float = 0.12
    pos_rem_ret_tp_multiplier: float = 1.60
    pos_tp_floor: float = 0.010
    pos_tp_min: float = 0.006
    pos_tp_max: float = 0.30

    # Fractional Kelly sizing parameters
    gamma_kelly: float = GAMMA_KELLY
    sigma_eq_hr: float = SIGMA_EQ_HR
    sigma_floor_hr: float = 0.015
    vol_damper_max: float = 1.35
    dd_slope: float = 2.0
    dd_damper_min: float = 0.35
    discrete_kelly_weight: float = 2.4
    edge_ret_weight: float = 18.0
    kelly_scale_min: float = 0.20
    kelly_scale_max: float = 1.50


def load_physics_config(config_path: str | Path | None = None) -> PhysicsConfig:
    """Load `PhysicsConfig` from YAML, falling back to built-in defaults for omitted keys."""
    if config_path is None:
        env_path = os.environ.get("TRADER_S1_PHYSICS_CONFIG")
        path = Path(env_path) if env_path else DEFAULT_PHYSICS_CONFIG_PATH
    else:
        path = Path(config_path)

    if not path.exists():
        return PhysicsConfig()

    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    exc = raw.get("excursion", {}) or {}
    ent = raw.get("entry", {}) or {}
    pos = raw.get("position", {}) or {}
    kel = raw.get("kelly", {}) or {}

    defaults = PhysicsConfig()

    def _f(section: dict[str, Any], key: str, default: float) -> float:
        return float(section[key]) if key in section and section[key] is not None else default

    return PhysicsConfig(
        c_mae_diff=_f(exc, "c_mae_diff", defaults.c_mae_diff),
        c_mae_fee=_f(exc, "c_mae_fee", defaults.c_mae_fee),
        c_mae_sat=_f(exc, "c_mae_sat", defaults.c_mae_sat),
        k_mae_tau=_f(exc, "k_mae_tau", defaults.k_mae_tau),
        c_mfe_diff=_f(exc, "c_mfe_diff", defaults.c_mfe_diff),
        c_mfe_fee=_f(exc, "c_mfe_fee", defaults.c_mfe_fee),
        c_mfe_sat=_f(exc, "c_mfe_sat", defaults.c_mfe_sat),
        k_mfe_tau=_f(exc, "k_mfe_tau", defaults.k_mfe_tau),
        sl_diff_weight=_f(exc, "sl_diff_weight", defaults.sl_diff_weight),
        sl_sat_weight=_f(exc, "sl_sat_weight", defaults.sl_sat_weight),
        tp_diff_weight=_f(exc, "tp_diff_weight", defaults.tp_diff_weight),
        tp_sat_weight=_f(exc, "tp_sat_weight", defaults.tp_sat_weight),
        tp_rr_floor_factor=_f(exc, "tp_rr_floor_factor", defaults.tp_rr_floor_factor),
        round_trip_fee_pct=_f(exc, "round_trip_fee_pct", defaults.round_trip_fee_pct),
        entry_horizon_hr=_f(ent, "horizon_hr", defaults.entry_horizon_hr),
        entry_est_risk_multiplier=_f(ent, "est_risk_multiplier", defaults.entry_est_risk_multiplier),
        entry_exp_ret_tp_multiplier=_f(ent, "exp_ret_tp_multiplier", defaults.entry_exp_ret_tp_multiplier),
        entry_min_tp_sl_ratio=_f(ent, "min_tp_sl_ratio", defaults.entry_min_tp_sl_ratio),
        entry_sl_min=_f(ent, "sl_min", defaults.entry_sl_min),
        entry_sl_max=_f(ent, "sl_max", defaults.entry_sl_max),
        entry_tp_min=_f(ent, "tp_min", defaults.entry_tp_min),
        entry_tp_max=_f(ent, "tp_max", defaults.entry_tp_max),
        entry_conf_threshold_override=(
            float(ent["conf_threshold_override"])
            if ent.get("conf_threshold_override") is not None
            else None
        ),
        entry_min_prob_profitable_override=(
            float(ent["min_prob_profitable_override"])
            if ent.get("min_prob_profitable_override") is not None
            else None
        ),
        entry_min_expected_return_override=(
            float(ent["min_expected_return_override"])
            if ent.get("min_expected_return_override") is not None
            else None
        ),
        entry_directional_logit_bias=_f(ent, "directional_logit_bias", defaults.entry_directional_logit_bias),
        entry_use_first_principles_exp_ret=(
            bool(ent["use_first_principles_exp_ret"])
            if ent.get("use_first_principles_exp_ret") is not None
            else defaults.entry_use_first_principles_exp_ret
        ),
        entry_exp_ret_c_tp=_f(ent, "exp_ret_c_tp", defaults.entry_exp_ret_c_tp),
        entry_exp_ret_c_sl=_f(ent, "exp_ret_c_sl", defaults.entry_exp_ret_c_sl),
        entry_min_open_range_pct=_f(ent, "min_open_range_pct", defaults.entry_min_open_range_pct),
        pos_base_horizon_hr=_f(pos, "base_horizon_hr", defaults.pos_base_horizon_hr),
        pos_elapsed_decay_rate=_f(pos, "elapsed_decay_rate", defaults.pos_elapsed_decay_rate),
        pos_min_horizon_hr=_f(pos, "min_horizon_hr", defaults.pos_min_horizon_hr),
        pos_profit_trail_threshold=_f(pos, "profit_trail_threshold", defaults.pos_profit_trail_threshold),
        pos_profit_trail_sl_factor=_f(pos, "profit_trail_sl_factor", defaults.pos_profit_trail_sl_factor),
        pos_profit_trail_sl_min=_f(pos, "profit_trail_sl_min", defaults.pos_profit_trail_sl_min),
        pos_profit_trail_sl_max=_f(pos, "profit_trail_sl_max", defaults.pos_profit_trail_sl_max),
        pos_cur_stop_decay=_f(pos, "cur_stop_decay", defaults.pos_cur_stop_decay),
        pos_sl_min=_f(pos, "sl_min", defaults.pos_sl_min),
        pos_sl_max=_f(pos, "sl_max", defaults.pos_sl_max),
        pos_rem_ret_tp_multiplier=_f(pos, "rem_ret_tp_multiplier", defaults.pos_rem_ret_tp_multiplier),
        pos_tp_floor=_f(pos, "tp_floor", defaults.pos_tp_floor),
        pos_tp_min=_f(pos, "tp_min", defaults.pos_tp_min),
        pos_tp_max=_f(pos, "tp_max", defaults.pos_tp_max),
        gamma_kelly=_f(kel, "gamma_kelly", defaults.gamma_kelly),
        sigma_eq_hr=_f(kel, "sigma_eq_hr", defaults.sigma_eq_hr),
        sigma_floor_hr=_f(kel, "sigma_floor_hr", defaults.sigma_floor_hr),
        vol_damper_max=_f(kel, "vol_damper_max", defaults.vol_damper_max),
        dd_slope=_f(kel, "dd_slope", defaults.dd_slope),
        dd_damper_min=_f(kel, "dd_damper_min", defaults.dd_damper_min),
        discrete_kelly_weight=_f(kel, "discrete_kelly_weight", defaults.discrete_kelly_weight),
        edge_ret_weight=_f(kel, "edge_ret_weight", defaults.edge_ret_weight),
        kelly_scale_min=_f(kel, "scale_min", defaults.kelly_scale_min),
        kelly_scale_max=_f(kel, "scale_max", defaults.kelly_scale_max),
    )


def compute_hourly_vol_rate(atr_pct: float, timeframe_mins: float = 15.0) -> float:
    """Convert per-bar ATR fraction into characteristic volatility rate sigma_hr [1/hr]."""
    tf = max(float(timeframe_mins), 1.0)
    return max(float(atr_pct), 1e-4) * (60.0 / tf)


def first_principles_excursion_bounds(
    atr_pct: float,
    timeframe_mins: float = 15.0,
    horizon_hr: float | None = None,
    fee_pct: float | None = None,
    cfg: PhysicsConfig | None = None,
) -> tuple[float, float]:
    """Compute dimensionless (stop_loss_pct, take_profit_pct) from Rosolver excursion laws."""
    c = cfg if cfg is not None else load_physics_config()
    pi_atr = max(float(atr_pct), 0.002)
    pi_fee = max(float(c.round_trip_fee_pct if fee_pct is None else fee_pct), 0.0)
    tau = max(float(c.entry_horizon_hr if horizon_hr is None else horizon_hr), 0.25)
    sigma_hr = compute_hourly_vol_rate(pi_atr, timeframe_mins)
    pi_tau = sigma_hr * tau
    sqrt_pi_tau = math.sqrt(pi_tau)

    # Adverse excursion (Stop-Loss) law: diffusive + friction floor, blended with saturation
    sl_diff = c.c_mae_diff * pi_atr * sqrt_pi_tau + c.c_mae_fee * pi_fee
    sl_sat = c.c_mae_sat * (1.0 - math.exp(-c.k_mae_tau * pi_tau))
    sl_raw = c.sl_diff_weight * sl_diff + c.sl_sat_weight * max(sl_sat, pi_atr)
    stop_loss = float(min(max(sl_raw, c.entry_sl_min), c.entry_sl_max))

    # Favorable excursion (Take-Profit) law: diffusive + saturating envelope
    tp_diff = c.c_mfe_diff * pi_atr * sqrt_pi_tau + c.c_mfe_fee * pi_fee
    tp_sat = c.c_mfe_sat * (1.0 - math.exp(-c.k_mfe_tau * pi_tau))
    rr_ratio = c.c_mfe_diff / max(c.c_mae_diff, 1e-6)
    tp_raw = max(c.tp_diff_weight * tp_diff + c.tp_sat_weight * tp_sat, stop_loss * rr_ratio * c.tp_rr_floor_factor)
    take_profit = float(min(max(tp_raw, c.entry_tp_min), c.entry_tp_max))
    return stop_loss, take_profit


def first_principles_expected_return(
    prob_profitable: float,
    take_profit: float,
    stop_loss: float,
    fee_pct: float | None = None,
    cfg: PhysicsConfig | None = None,
) -> float:
    """Compute direction-symmetric expected return from Rosolver excursion bounds.

    Dimensionally verified (`Passed`) and Huber-calibrated (`R^2 = 0.4055`,
    condition number `1.251`):
        E[R] = c_tp * p_prof * G_tp - c_sl * (1 - p_prof) * S_sl - f_rt
    """
    c = cfg if cfg is not None else load_physics_config()
    eff_fee = max(float(c.round_trip_fee_pct if fee_pct is None else fee_pct), 0.0)
    p = min(max(float(prob_profitable), 0.0), 1.0)
    g_tp = max(float(take_profit), 0.0)
    s_sl = max(float(stop_loss), 0.0)
    return float(c.entry_exp_ret_c_tp * p * g_tp - c.entry_exp_ret_c_sl * (1.0 - p) * s_sl - eff_fee)


def first_principles_kelly_multiplier(
    prob_profitable: float,
    expected_return: float,
    stop_loss: float,
    take_profit: float,
    atr_pct: float,
    timeframe_mins: float = 15.0,
    recent_drawdown: float = 0.0,
    fee_pct: float | None = None,
    cfg: PhysicsConfig | None = None,
) -> float:
    """Compute volatility- & drawdown-damped fractional Kelly stake multiplier."""
    c = cfg if cfg is not None else load_physics_config()
    eff_fee = float(c.round_trip_fee_pct if fee_pct is None else fee_pct)
    p = min(max(float(prob_profitable), 0.01), 0.99)
    q = 1.0 - p
    net_tp = max(float(take_profit) - eff_fee, 1e-4)
    net_sl = max(float(stop_loss) + eff_fee, 1e-4)
    payoff_b = net_tp / net_sl

    discrete_kelly = max(0.0, p - (q / max(payoff_b, 1e-4)))
    edge_ret = max(0.0, float(expected_return) - eff_fee)
    sigma_hr = compute_hourly_vol_rate(atr_pct, timeframe_mins)

    vol_damper = min(c.vol_damper_max, c.sigma_eq_hr / max(sigma_hr, c.sigma_floor_hr))
    dd_damper = max(c.dd_damper_min, 1.0 - c.dd_slope * max(0.0, float(recent_drawdown)))

    raw_mult = (
        c.gamma_kelly
        * (c.discrete_kelly_weight * discrete_kelly + c.edge_ret_weight * edge_ret)
        * vol_damper
        * dd_damper
    )
    return float(min(max(raw_mult, c.kelly_scale_min), c.kelly_scale_max))
