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


try:
    from freqtrade.constants import Config  # type: ignore[import-untyped]
    from freqtrade.optimize.hyperopt_loss_interface import IHyperOptLoss  # type: ignore[import-untyped]
except ImportError:
    class Config(dict):  # type: ignore[no-redef]
        pass

    class IHyperOptLoss:  # type: ignore[no-redef]
        pass


# ------------------------------------------------------------------
# Tunable parameters
# ------------------------------------------------------------------
K = 10                     # Fixed trades per coherent experience unit (chunk)
MIN_CHUNKS = 5             # Minimum chunks required for stable moment coupling (50 trades at K=10)
P_EXPONENT = 1.1           # Monotone utility exponent
IDEAL_ALPHA = -1.0         # Target cofactor expectation (for s_obs in [-1, 1])
LAMBDA_ALPHA = 500.0       # Penalty multiplier for normalized macro alpha_s_sil
LAMBDA_COUPLING = 500.0    # Penalty multiplier for micro trajectory coupling (rho_pn_sq)
EPS = 1e-12                # Safety floor
TARGET_PROFIT_SCALE = 1.0  # Normalization scale for profit reward term


def _invalid_result(n_trades: int, eff_k: int, total_profit: float) -> dict[str, Any]:
    return {
        "loss": 1e6,
        "valid": False,
        "n_trades": n_trades,
        "chunk_size": eff_k,
        "n_chunks": 0,
        "total_profit": float(total_profit) if np.isfinite(total_profit) else 0.0,
        "norm_alpha_s_sil": 1.0,
        "rho_pn_sq": 1.0,
        "alpha_health": 0.0,
        "decoupling": 0.0,
        "s_obs": 0.0,
    }


def evaluate_dual_objective_loss(
    profits: Sequence[float] | np.ndarray,
    *,
    chunk_size: int = K,
    min_chunks: int = MIN_CHUNKS,
    p_exponent: float = P_EXPONENT,
    ideal_alpha: float = IDEAL_ALPHA,
    lambda_alpha: float = LAMBDA_ALPHA,
    lambda_coupling: float = LAMBDA_COUPLING,
    target_profit_scale: float = TARGET_PROFIT_SCALE,
) -> dict[str, Any]:
    """Compute GRG Dual-Objective SGO loss and structural diagnostics on a profit stream.

    ``chunk_size`` is held strictly fixed across candidates because ``rho_pn_sq``
    depends on the chunk aggregation horizon ``K`` (shrinking ``K`` artificially
    slashes ``rho_pn_sq`` and biases hyperopt toward starved low-trade gates).

    Loss formula (minimized):
        Loss = -(total_profit / target_profit_scale)
               + lambda_alpha    * norm_alpha_s_sil
               + lambda_coupling * rho_pn_sq
    """
    arr = np.asarray(profits, dtype=np.float64).reshape(-1)
    n_trades = int(arr.size)
    eff_k = int(chunk_size)
    req_chunks = max(2, int(min_chunks))

    if eff_k < 2 or n_trades == 0 or not np.all(np.isfinite(arr)):
        finite_sum = float(np.sum(arr[np.isfinite(arr)])) if n_trades else 0.0
        return _invalid_result(n_trades, max(eff_k, 0), finite_sum)

    if n_trades < eff_k * req_chunks:
        return _invalid_result(n_trades, eff_k, float(np.sum(arr)))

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
    if not (np.isfinite(norm_alpha) and np.isfinite(rho_pn_sq) and np.isfinite(loss)):
        return _invalid_result(n_trades, eff_k, total_profit)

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
        chunk_size = int(kwargs.get("chunk_size", K))
        min_chunks = max(2, int(kwargs.get("min_chunks", MIN_CHUNKS)))
        if trade_count < chunk_size * min_chunks:
            return 1e6
        profits = results["profit_abs"].to_numpy(dtype=np.float64)
        out = evaluate_dual_objective_loss(
            profits,
            chunk_size=chunk_size,
            min_chunks=min_chunks,
            p_exponent=float(kwargs.get("p_exponent", P_EXPONENT)),
            ideal_alpha=float(kwargs.get("ideal_alpha", IDEAL_ALPHA)),
            lambda_alpha=float(kwargs.get("lambda_alpha", LAMBDA_ALPHA)),
            lambda_coupling=float(kwargs.get("lambda_coupling", LAMBDA_COUPLING)),
            target_profit_scale=float(kwargs.get("target_profit_scale", TARGET_PROFIT_SCALE)),
        )
        return float(out["loss"])
