"""Unit tests for scripts/dualObjectiveHyperOptLoss.py."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dualObjectiveHyperOptLoss import (  # noqa: E402
    DualObjectiveSGOHyperOptLoss,
    K,
    MIN_CHUNKS,
    evaluate_dual_objective_loss,
)


def test_rejects_under_min_chunks_including_single_chunk():
    # 10, 19, and 49 trades must all be rejected at default K=10, MIN_CHUNKS=5
    for n in (0, 5, 10, 19, K * MIN_CHUNKS - 1):
        res = evaluate_dual_objective_loss(np.full(n, 5.0))
        assert res["valid"] is False
        assert res["loss"] == 1e6
        assert res["n_chunks"] == 0


def test_accepts_exact_min_chunks_with_fixed_k():
    rng = np.random.default_rng(11)
    good = np.where(rng.random(120) < 0.55, 8.0, -4.0)
    bad = np.where(rng.random(120) < 0.35, 4.0, -8.0)

    res_good = evaluate_dual_objective_loss(good)
    res_bad = evaluate_dual_objective_loss(bad)

    assert res_good["valid"] is True
    assert res_bad["valid"] is True
    assert res_good["chunk_size"] == K
    assert res_good["n_chunks"] == 12
    assert res_good["loss"] < res_bad["loss"]
    assert res_good["alpha_health"] > res_bad["alpha_health"]


def test_rejects_non_finite_profits():
    arr = np.full(60, 3.0)
    arr[17] = np.nan
    res_nan = evaluate_dual_objective_loss(arr)
    assert res_nan["valid"] is False
    assert res_nan["loss"] == 1e6

    arr[17] = np.inf
    res_inf = evaluate_dual_objective_loss(arr)
    assert res_inf["valid"] is False
    assert res_inf["loss"] == 1e6


def test_hyperopt_loss_wrapper_enforces_min_chunks_and_scores_valid():
    now = datetime.now(timezone.utc)
    df_small = pd.DataFrame({"profit_abs": [5.0] * 15})
    loss_small = DualObjectiveSGOHyperOptLoss.hyperopt_loss_function(
        results=df_small,
        trade_count=15,
        min_date=now,
        max_date=now,
        config={},
        processed={},
        backtest_stats={},
        starting_balance=1000.0,
    )
    assert loss_small == 1e6

    rng = np.random.default_rng(23)
    df_valid = pd.DataFrame({"profit_abs": np.where(rng.random(80) < 0.55, 10.0, -5.0)})
    loss_valid = DualObjectiveSGOHyperOptLoss.hyperopt_loss_function(
        results=df_valid,
        trade_count=80,
        min_date=now,
        max_date=now,
        config={},
        processed={},
        backtest_stats={},
        starting_balance=1000.0,
    )
    assert np.isfinite(loss_valid)
    assert loss_valid < 1e6
