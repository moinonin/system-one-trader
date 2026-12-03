"""DualObjectiveSGOHyperOptLoss powered by `grg` for System 1 Trader optimization.

Aligns Macro Gap Misalignment (`norm_alpha_s_sil`) and Micro Trajectory Coupling
(`rho_pn_sq`) via `grg.calculate_moment_sgo_metrics` into a unified, scale-invariant
loss minimized during threshold, timeframe, and parameter optimization.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Sequence

import grg
import numpy as np
from pandas import DataFrame


class Config(dict):
    pass


class IHyperOptLoss:
    pass


# ------------------------------------------------------------------
# Tunable parameters
# ------------------------------------------------------------------
K = 10                     # Default trades per coherent experience unit (chunk)
MIN_CHUNKS = 2             # Minimum chunks required for moment coupling
P_EXPONENT = 1.1           # Monotone utility exponent
IDEAL_ALPHA = -1.0         # Target cofactor expectation (for s_obs in [-1, 1])
LAMBDA_ALPHA = 500.0       # Penalty multiplier for normalized macro alpha_s_sil
LAMBDA_COUPLING = 500.0    # Penalty multiplier for micro trajectory coupling (rho_pn_sq)
EPS = 1e-12                # Safety floor
TARGET_PROFIT_SCALE = 1.0  # Normalization scale for profit reward term


def evaluate_dual_objective_loss(
    profits: Sequence[float] | np.ndarray,
    *,
    chunk_size: int = K,
    p_exponent: float = P_EXPONENT,
    ideal_alpha: float = IDEAL_ALPHA,
    lambda_alpha: float = LAMBDA_ALPHA,
    lambda_coupling: float = LAMBDA_COUPLING,
    target_profit_scale: float = TARGET_PROFIT_SCALE,
    adaptive_chunk: bool = False,
) -> dict[str, Any]:
    """Compute GRG Dual-Objective SGO loss and structural diagnostics on a profit stream.

    Loss formula (minimized):
        Loss = -(total_profit / target_profit_scale)
               + lambda_alpha    * norm_alpha_s_sil
               + lambda_coupling * rho_pn_sq
    """
    arr = np.asarray(profits, dtype=np.float64).reshape(-1)
    n_trades = int(arr.size)
    eff_k = int(chunk_size)
    if adaptive_chunk and n_trades < eff_k * MIN_CHUNKS and n_trades >= MIN_CHUNKS * 2:
        eff_k = max(2, n_trades // MIN_CHUNKS)

    if n_trades < eff_k:
        return {
            "loss": 1e6,
            "valid": False,
            "n_trades": n_trades,
            "chunk_size": eff_k,
            "n_chunks": 0,
            "total_profit": float(np.sum(arr)) if n_trades else 0.0,
            "norm_alpha_s_sil": 1.0,
            "rho_pn_sq": 1.0,
            "alpha_health": 0.0,
            "decoupling": 0.0,
            "s_obs": 0.0,
        }

    m = n_trades // eff_k
    outcome_units = [arr[i * eff_k : (i + 1) * eff_k] for i in range(m)]
    metrics = grg.calculate_moment_sgo_metrics(
        outcome_units,
        utility_power=float(p_exponent),
        ideal_alpha=float(ideal_alpha),
    )

    total_profit = float(np.sum(arr))
    norm_alpha = float(metrics.get("norm_alpha_s_sil", metrics.get("normalized_alpha_s_sil", 1.0)))
    rho_pn_sq = float(metrics.get("rho_pn_sq", 1.0))

    profit_reward = total_profit / (float(target_profit_scale) + EPS)
    loss = -profit_reward + float(lambda_alpha) * norm_alpha + float(lambda_coupling) * rho_pn_sq
    return {
        "loss": float(loss),
        "valid": True,
        "n_trades": n_trades,
        "chunk_size": eff_k,
        "n_chunks": m,
        "total_profit": round(total_profit, 6),
        "norm_alpha_s_sil": round(norm_alpha, 6),
        "rho_pn_sq": round(rho_pn_sq, 6),
        "alpha_health": round(float(metrics.get("alpha_health", 1.0 - norm_alpha)), 6),
        "decoupling": round(float(metrics.get("decoupling", 1.0 - rho_pn_sq)), 6),
        "s_obs": round(float(metrics.get("s_obs", 0.0)), 6),
    }


class DualObjectiveSGOHyperOptLoss(IHyperOptLoss):
    """Unified GRG hyperopt loss rewarding total profit while penalizing macro/micro misalignment."""

    @staticmethod
    def hyperopt_loss_function(
        *,
        results: DataFrame,
        trade_count: int,
        min_date: datetime,
        max_date: datetime,
        config: Config,
        processed: Dict[str, DataFrame],
        backtest_stats: Dict[str, Any],
        starting_balance: float,
        **kwargs,
    ) -> float:
        if trade_count < K:
            return 1e6
        profits = results["profit_abs"].to_numpy(dtype=np.float64)
        out = evaluate_dual_objective_loss(
            profits,
            chunk_size=int(kwargs.get("chunk_size", K)),
            p_exponent=float(kwargs.get("p_exponent", P_EXPONENT)),
            ideal_alpha=float(kwargs.get("ideal_alpha", IDEAL_ALPHA)),
            lambda_alpha=float(kwargs.get("lambda_alpha", LAMBDA_ALPHA)),
            lambda_coupling=float(kwargs.get("lambda_coupling", LAMBDA_COUPLING)),
            target_profit_scale=float(kwargs.get("target_profit_scale", TARGET_PROFIT_SCALE)),
            adaptive_chunk=bool(kwargs.get("adaptive_chunk", False)),
        )
        return float(out["loss"])
