"""Chronological sweep & GRG Dual-Objective SGO optimization across 1m, 3m, 5m, 15m.

Selects `(conf_thr, p_prof_thr, min_exp_ret)` on the chronological validation split by
minimizing `DualObjectiveSGOHyperOptLoss` (`grg.calculate_moment_sgo_metrics`), then
evaluates both the GRG-optimal point and full threshold grid on the unseen final 15% holdout.

Live parity (this script must reproduce the deployed policy, not an easier proxy):

* **Entry direction** uses the *dominant directional side* exactly as
  ``trader_s1.model.SystemOneTraderModel.evaluate_entry`` does: the side with
  the larger probability is evaluated and may be vetoed by the thresholds.
  The previous ``argmax``-with-``DO_NOTHING``-skip policy silently discarded
  every window whose class-2 probability was the largest, which is not what
  the live loop does.
* **Entry expected return** uses the deployed first-principles, direction-symmetric
  law (``first_principles_expected_return``) when
  ``entry.use_first_principles_exp_ret`` is enabled in ``config/physics.yaml``,
  and the legacy signed-move proxy otherwise.  Per-row ATR and timeframe feed
  the excursion bounds, so 1m/3m/5m/15m each get their own SL/TP.
* **Directional prior** applies ``entry.directional_logit_bias`` to the raw
  logits before the softmax, exactly as ``evaluate_entry`` does.
* **Round-trip execution cost** is the actual paper/live cost from
  ``config/default.yaml``: 2 x 5.5 bps taker fee + 2 x 2 bps slippage
  = 15 bps = 0.0015.  The previous 0.0012 assumption understated costs.
* **Position head** is fitted and evaluated chronologically alongside the
  entry head, because the deployed loop consults it on every newly closed bar
  after the minimum-hold grace window.

Scientific limitation
---------------------
The cached corpus supports *independent* entry-threshold evaluation and
*position-checkpoint* evaluation.  It does **not** support a continuous
multi-hour portfolio backtest: the corpus stores realized trade outcomes and
two intra-trade checkpoints per trade, not a continuous bar-by-bar position
ledger.  Any number reported here for "position behaviour" is therefore a
checkpoint-classification metric, not a simulated portfolio equity curve.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_and_calibrate_s1 import (  # noqa: E402
    build_datasets,
    corpus_cache_tag,
    corpus_db_specs,
    fetch_or_load_candles,
    load_sqlite_corpus,
    parse_corpus_selection,
)
from dualObjectiveHyperOptLoss import evaluate_dual_objective_loss  # noqa: E402
from trader_s1.model import (  # noqa: E402
    SystemOneTraderModel,
    _softmax,
    expected_calibration_error,
)
from trader_s1.physics import (  # noqa: E402
    PhysicsConfig,
    first_principles_excursion_bounds,
    first_principles_expected_return,
)

TIMEFRAMES: list[int] = [1, 3, 5, 15]
# Grid spans around the production gates in config/physics.yaml
# (conf 0.40, p_profitable 0.35, min_expected_return 0.001) so the sweep can
# show whether the deployed point is actually the best one.
CONF_THRESHOLDS: list[float] = [0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.55]
PPROF_THRESHOLDS: list[float] = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
MIN_EXP_RETS: list[float] = [-0.005, -0.002, 0.0, 0.0005, 0.0010, 0.0015, 0.0020]
# config/default.yaml: paper.taker_fee=0.00055 (5.5 bps/side),
# paper.slippage_bps=2 (2 bps/side) -> 2*(5.5+2) = 15 bps round trip.
ROUND_TRIP_FEE: float = 0.0015
STAKE_USDT: float = 100.0

# Acceptance criteria for promoting a candidate to production.  A candidate
# that fails ANY criterion is reported but never activated.
ACCEPTANCE = {
    "min_holdout_trades": 20,
    "min_profit_factor": 1.10,
    "min_cum_return_pct": 0.0,
    "max_drawdown_pct": 40.0,
    "max_best_fold_share": 1.5,
    "max_entry_ece": 0.25,
    "max_position_ece": 0.35,
    "min_position_accuracy": 0.45,
}

# Deployed gates from config/physics.yaml (p_profitable lowered 0.35 -> 0.25).
PRODUCTION_GATES = {"conf_thr": 0.40, "p_prof_thr": 0.25, "min_exp_ret": 0.001}


def _profit_factor(rets: list[float]) -> float:
    gp = sum(v for v in rets if v > 0)
    gl = abs(sum(v for v in rets if v < 0))
    if gp == 0.0 and gl == 0.0:
        return 0.0
    return round(gp / max(gl, 1e-6), 3)


def _max_drawdown_pct(rets: list[float]) -> float:
    if not rets:
        return 0.0
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in rets:
        eq *= max(1e-6, 1.0 + r)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)
    return round(max_dd * 100.0, 2)


def _entry_probs(
    model: SystemOneTraderModel,
    X: np.ndarray,
    cfg: PhysicsConfig,
) -> np.ndarray:
    """Entry probabilities exactly as ``evaluate_entry`` computes them.

    Applies the Bayes directional prior (``directional_logit_bias``) before the
    softmax; the deployed live path does this and the sweep must match it.
    """
    logits = model._entry_raw_logits(X).copy()
    if cfg.entry_directional_logit_bias != 0.0:
        half_bias = 0.5 * float(cfg.entry_directional_logit_bias)
        logits[:, 0] += half_bias
        logits[:, 1] -= half_bias
    return _softmax(logits, model.entry_temp)


def _row_expected_return(
    row: dict[str, Any],
    prob_prof: float,
    cfg: PhysicsConfig,
) -> float:
    """Per-row expected return matching the deployed entry gate.

    Uses the remodeled, direction-symmetric first-principles law when enabled
    in ``config/physics.yaml``; otherwise falls back to the legacy signed-move
    proxy.  ATR and timeframe are taken from the row's own feature summary so
    each timeframe gets its own excursion bounds.
    """
    if cfg.entry_use_first_principles_exp_ret:
        feats = row.get("feat_summary", {})
        atr = max(float(feats.get("atr_pct_14", 0.008)), 0.003)
        tf_mins = float(str(row.get("timeframe", "15m")).rstrip("m"))
        stop_loss, take_profit = first_principles_excursion_bounds(
            atr_pct=atr,
            timeframe_mins=tf_mins,
            horizon_hr=cfg.entry_horizon_hr,
            cfg=cfg,
        )
        return first_principles_expected_return(
            prob_profitable=prob_prof,
            take_profit=take_profit,
            stop_loss=stop_loss,
            cfg=cfg,
        )
    return float("nan")


def _dominant_direction(probs: np.ndarray) -> int:
    """Live entry policy: evaluate the dominant directional side.

    Mirrors ``evaluate_entry``: class 0 (GO_LONG) when ``p_long >= p_short``,
    otherwise class 1 (GO_SHORT).  The no-trade class never suppresses the
    direction here; the thresholds are what veto the trade.
    """
    return 0 if float(probs[0]) >= float(probs[1]) else 1


def _summarize_rets(
    taken_rets: list[float],
    n_real: int,
    skipped_no_edge: int,
    gate_pass: dict[str, int],
    c_thr: float,
    p_thr: float,
    min_exp: float,
) -> dict[str, Any]:
    n_taken = len(taken_rets)
    n_real = max(n_real, 1)
    win_rate = sum(1 for x in taken_rets if x > 0) / n_taken if n_taken else 0.0
    cum_ret = sum(taken_rets) * 100.0
    avg_ret = (cum_ret / n_taken) if n_taken else 0.0
    std_ret = float(np.std(taken_rets)) if n_taken > 1 else 0.0
    sharpe_like = (float(np.mean(taken_rets)) / (std_ret + 1e-4) * np.sqrt(n_taken)) if n_taken else 0.0

    # Evaluate DualObjectiveSGOHyperOptLoss on USDT profit stream
    profits_usdt = [r * STAKE_USDT for r in taken_rets]
    grg_res = evaluate_dual_objective_loss(profits_usdt, chunk_size=10, adaptive_chunk=True)

    return {
        "conf_thr": c_thr,
        "p_prof_thr": p_thr,
        "min_exp_ret": min_exp,
        "trades_taken": n_taken,
        "skipped_no_edge": skipped_no_edge,
        "gate_pass_counts": gate_pass,
        "trade_rate_pct": round(n_taken / n_real * 100.0, 1),
        "win_rate": round(win_rate, 4),
        "cum_return_pct": round(cum_ret, 2),
        "avg_return_pct": round(avg_ret, 3),
        "profit_factor": _profit_factor(taken_rets),
        "max_dd_pct": _max_drawdown_pct(taken_rets),
        "sharpe_like": round(sharpe_like, 3),
        "grg_loss": round(float(grg_res["loss"]), 3),
        "grg_valid": bool(grg_res["valid"]),
        "norm_alpha_s_sil": grg_res["norm_alpha_s_sil"],
        "rho_pn_sq": grg_res["rho_pn_sq"],
        "alpha_health": grg_res["alpha_health"],
        "decoupling": grg_res["decoupling"],
    }


def _eval_policy_on_split(
    probs_mat: np.ndarray,
    signed_moves: np.ndarray,
    rows: list[dict[str, Any]],
    model: SystemOneTraderModel,
    c_thr: float,
    p_thr: float,
    min_exp: float,
    cfg: PhysicsConfig,
    return_raw: bool = False,
) -> dict[str, Any]:
    real_rows = [(i, r) for i, r in enumerate(rows) if r["kind"] == "real_trade"]
    taken_rets: list[float] = []
    skipped_no_edge = 0
    gate_pass = {"conf": 0, "p_prof": 0, "exp_ret": 0, "all": 0}
    for local_i, r in real_rows:
        probs = probs_mat[local_i]
        dir_idx = _dominant_direction(probs)
        conf = float(probs[dir_idx])
        p_prof = float(model.entry_prof_iso.predict([1.0 - probs[2]])[0])
        exp_ret = _row_expected_return(r, p_prof, cfg)
        if np.isnan(exp_ret):
            sm = float(signed_moves[local_i])
            exp_ret = (
                max(sm - ROUND_TRIP_FEE, (p_prof - 0.46) * 0.03)
                if dir_idx == 0
                else max(-sm - ROUND_TRIP_FEE, (p_prof - 0.46) * 0.03)
            )
        if conf >= c_thr and p_prof >= p_thr and exp_ret >= min_exp:
            gate_pass["all"] += 1
            pred_dir = 1.0 if dir_idx == 0 else -1.0
            taken_rets.append(float(pred_dir * r["signed_asset_ret"] - ROUND_TRIP_FEE))
        else:
            skipped_no_edge += 1
        if conf >= c_thr:
            gate_pass["conf"] += 1
        if p_prof >= p_thr:
            gate_pass["p_prof"] += 1
        if exp_ret >= min_exp:
            gate_pass["exp_ret"] += 1

    out = _summarize_rets(taken_rets, len(real_rows), skipped_no_edge, gate_pass, c_thr, p_thr, min_exp)
    if return_raw:
        out["_raw"] = {
            "taken_rets": taken_rets,
            "n_real": len(real_rows),
            "skipped": skipped_no_edge,
            "gate_pass": gate_pass,
        }
    return out


def _fit_and_eval_position_head(
    pos_rows: list[dict[str, Any]],
    tr_end: int | None = None,
    va_end: int | None = None,
    te_end: int | None = None,
    return_raw: bool = False,
) -> dict[str, Any]:
    """Fit the Position Head chronologically and report out-of-sample behaviour.

    The corpus holds two intra-trade checkpoints per trade (35% and 70% of
    the completed trajectory).  We fit on the first 70% of checkpoints,
    calibrate on the next 15%, and evaluate on the unseen final 15%.

    This is a *checkpoint classification* evaluation.  It does not simulate a
    continuous position ledger and therefore does not produce a portfolio
    equity curve.
    """
    if len(pos_rows) < 60:
        return {
            "available": False,
            "reason": f"only {len(pos_rows)} position checkpoints; need >= 60",
        }

    n = len(pos_rows)
    if tr_end is None:
        tr_end = int(0.70 * n)
    if va_end is None:
        va_end = int(0.85 * n)
    tr_end = max(0, min(int(tr_end), n))
    va_end = max(tr_end, min(int(va_end), n))
    if te_end is None:
        te_end = n
    te_end = max(va_end, min(int(te_end), n))

    X = np.array([r["x"] for r in pos_rows], dtype=np.float64)
    emp = np.array([r["emp_probs"] for r in pos_rows], dtype=np.float64)
    emp = emp / np.sum(emp, axis=1, keepdims=True)
    y = np.array([r["hard_y"] for r in pos_rows], dtype=np.int64)
    rem = np.array([r["rem_ret"] for r in pos_rows], dtype=np.float64)

    model = SystemOneTraderModel()
    cal = model.fit_position(
        X[:tr_end], emp[:tr_end], y[:tr_end], rem[:tr_end], X[tr_end:va_end], y[tr_end:va_end]
    )

    X_te = X[va_end:te_end]
    y_te = y[va_end:te_end]
    probs = _softmax(model._pos_raw_logits(X_te), model.pos_temp)
    pred = np.argmax(probs, axis=1)
    acc = float(np.mean(pred == y_te)) if len(y_te) else 0.0
    ece = expected_calibration_error(probs, y_te) if len(y_te) else 0.0

    # Out-of-sample confusion over the four position classes.
    classes = ["HOLD", "EXIT", "REDUCE_POSITION", "INCREASE_POSITION"]
    confusion = {cls: {c2: 0 for c2 in classes} for cls in classes}
    for true, guessed in zip(y_te, pred):
        confusion[classes[int(true)]][classes[int(guessed)]] += 1

    # How often does the head call EXIT on a fresh checkpoint?  That was the
    # live failure mode (EXIT on the first evaluation of every trade).
    exit_rate = float(np.mean(pred == 1)) if len(pred) else 0.0
    hold_rate = float(np.mean(pred == 0)) if len(pred) else 0.0

    # Elapsed-time distribution of the out-of-sample checkpoints.
    elapsed = np.array(
        [r["feat_summary"].get("elapsed_minutes", 0.0) for r in pos_rows[va_end:te_end]],
        dtype=np.float64,
    )

    result = {
        "available": True,
        "checkpoints_total": n,
        "checkpoints_holdout": int(len(y_te)),
        "calibration": cal,
        "holdout_accuracy": round(acc, 4),
        "holdout_ece": round(ece, 4),
        "holdout_confusion": confusion,
        "predicted_exit_rate": round(exit_rate, 4),
        "predicted_hold_rate": round(hold_rate, 4),
        "holdout_elapsed_minutes_p05_p50_p95": (
            [round(float(v), 1) for v in np.percentile(elapsed, [5, 50, 95])]
            if len(elapsed)
            else []
        ),
        "note": (
            "checkpoint classification only; the corpus has no continuous "
            "bar-by-bar position ledger, so this is not a portfolio backtest"
        ),
    }
    if return_raw:
        result["_raw"] = {"y": y_te, "probs": probs, "pred": pred}
    return result


def _acceptance_report(
    holdout_entry: dict[str, Any],
    position: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = [
        {
            "name": "min_holdout_trades",
            "value": holdout_entry["trades_taken"],
            "threshold": ACCEPTANCE["min_holdout_trades"],
            "passed": holdout_entry["trades_taken"] >= ACCEPTANCE["min_holdout_trades"],
        },
        {
            "name": "min_profit_factor",
            "value": holdout_entry["profit_factor"],
            "threshold": ACCEPTANCE["min_profit_factor"],
            "passed": holdout_entry["profit_factor"] >= ACCEPTANCE["min_profit_factor"],
        },
        {
            "name": "min_cum_return_pct",
            "value": holdout_entry["cum_return_pct"],
            "threshold": ACCEPTANCE["min_cum_return_pct"],
            "passed": holdout_entry["cum_return_pct"] > ACCEPTANCE["min_cum_return_pct"],
        },
    ]
    if position.get("available"):
        checks.append(
            {
                "name": "min_position_accuracy",
                "value": position["holdout_accuracy"],
                "threshold": ACCEPTANCE["min_position_accuracy"],
                "passed": position["holdout_accuracy"] >= ACCEPTANCE["min_position_accuracy"],
            }
        )
        checks.append(
            {
                "name": "max_position_ece",
                "value": position["holdout_ece"],
                "threshold": ACCEPTANCE["max_position_ece"],
                "passed": position["holdout_ece"] <= ACCEPTANCE["max_position_ece"],
            }
        )
    else:
        checks.append(
            {
                "name": "position_head_evaluable",
                "value": position.get("reason", "unavailable"),
                "threshold": "available",
                "passed": False,
            }
        )
    if "max_dd_pct" in holdout_entry:
        checks.append(
            {
                "name": "max_drawdown_pct",
                "value": holdout_entry["max_dd_pct"],
                "threshold": ACCEPTANCE["max_drawdown_pct"],
                "passed": holdout_entry["max_dd_pct"] <= ACCEPTANCE["max_drawdown_pct"],
            }
        )
    fold_rets = holdout_entry.get("fold_returns_pct")
    if fold_rets:
        total = float(holdout_entry["cum_return_pct"])
        best = max([float(x) for x in fold_rets] + [0.0])
        share = (best / total) if total > 0 else None
        checks.append(
            {
                "name": "max_best_fold_share",
                "value": round(share, 3) if share is not None else "n/a",
                "threshold": ACCEPTANCE["max_best_fold_share"],
                "passed": share is not None and share <= ACCEPTANCE["max_best_fold_share"],
            }
        )
    return {
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
    }


def _entry_arrays(entry_rows: list[dict[str, Any]]):
    X = np.array([r["x"] for r in entry_rows], dtype=np.float64)
    emp = np.array([r["emp_probs"] for r in entry_rows], dtype=np.float64)
    emp = emp / np.sum(emp, axis=1, keepdims=True)
    y = np.array([r["hard_y"] for r in entry_rows], dtype=np.int64)
    asset_ret = np.array([r["signed_asset_ret"] for r in entry_rows], dtype=np.float64)
    risk = np.array([r["realized_risk"] for r in entry_rows], dtype=np.float64)
    prof = np.array([r["profitable"] for r in entry_rows], dtype=np.int64)
    return X, emp, y, asset_ret, risk, prof


def _fit_entry_model(
    arrays,
    tr_end: int,
    va_end: int,
) -> tuple[SystemOneTraderModel, dict[str, Any]]:
    X, emp, y, asset_ret, risk, prof = arrays
    model = SystemOneTraderModel()
    cal = model.fit_entry(
        X[:tr_end],
        emp[:tr_end],
        y[:tr_end],
        asset_ret[:tr_end],
        risk[:tr_end],
        prof[:tr_end],
        X[tr_end:va_end],
        y[tr_end:va_end],
        asset_ret[tr_end:va_end],
        prof[tr_end:va_end],
        trade_side_val=np.ones(va_end - tr_end, dtype=np.float64),
    )
    return model, cal


def _select_val_gates(
    model: SystemOneTraderModel,
    X_va: np.ndarray,
    va_rows: list[dict[str, Any]],
    cfg: PhysicsConfig,
) -> list[dict[str, Any]]:
    va_probs = _entry_probs(model, X_va, cfg)
    va_sm = model.entry_ret_reg.predict(X_va)
    candidates = [
        _eval_policy_on_split(va_probs, va_sm, va_rows, model, c_thr, p_thr, m_exp, cfg)
        for c_thr in CONF_THRESHOLDS
        for p_thr in PPROF_THRESHOLDS
        for m_exp in MIN_EXP_RETS
    ]
    candidates.sort(key=lambda g: (g["grg_loss"], -g["cum_return_pct"]))
    return candidates


def _pool_position(raws: list[dict[str, Any]]) -> dict[str, Any]:
    if not raws:
        return {"available": False, "reason": "no walk-forward position checkpoints"}
    y = np.concatenate([r["_raw"]["y"] for r in raws])
    probs = np.concatenate([r["_raw"]["probs"] for r in raws])
    pred = np.concatenate([r["_raw"]["pred"] for r in raws])
    classes = ["HOLD", "EXIT", "REDUCE_POSITION", "INCREASE_POSITION"]
    confusion = {cls: {c2: 0 for c2 in classes} for cls in classes}
    for true, guessed in zip(y, pred):
        confusion[classes[int(true)]][classes[int(guessed)]] += 1
    return {
        "available": True,
        "checkpoints_holdout": int(len(y)),
        "holdout_accuracy": round(float(np.mean(pred == y)), 4),
        "holdout_ece": round(expected_calibration_error(probs, y), 4),
        "holdout_confusion": confusion,
        "predicted_exit_rate": round(float(np.mean(pred == 1)), 4),
        "predicted_hold_rate": round(float(np.mean(pred == 0)), 4),
        "note": "pooled walk-forward checkpoint classification (not a portfolio backtest)",
    }


def _walk_forward(
    entry_rows: list[dict[str, Any]],
    pos_rows: list[dict[str, Any]],
    n_folds: int = 4,
) -> dict[str, Any]:
    """Expanding-window walk-forward evaluation.

    The last 45% of the corpus is split into ``n_folds`` contiguous test
    blocks.  Each fold trains on everything before its own validation window,
    calibrates on that window, selects gates on it, and scores the next unseen
    block.  Pooling the test blocks yields ~3x the sample of a single 15%
    holdout while keeping every scored trade genuinely out-of-sample.
    """
    X_e, emp_e, y_e, asset_ret_e, risk_e, prof_e = _entry_arrays(entry_rows)
    arrays = (X_e, emp_e, y_e, asset_ret_e, risk_e, prof_e)
    n = len(entry_rows)
    n_pos = len(pos_rows)
    test_span = 0.45
    val_span = 0.10
    block = test_span / n_folds
    fold_reports: list[dict[str, Any]] = []
    pooled_rets: list[float] = []
    pooled_gate = {"conf": 0, "p_prof": 0, "exp_ret": 0, "all": 0}
    pooled_real = 0
    prod_rets: list[float] = []
    prod_gate = {"conf": 0, "p_prof": 0, "exp_ret": 0, "all": 0}
    prod_real = 0
    pooled_fold_rets: list[float] = []
    prod_fold_rets: list[float] = []
    pos_raws: list[dict[str, Any]] = []

    for k in range(n_folds):
        te_start = int(round(n * (0.55 + block * k)))
        te_end = n if k == n_folds - 1 else int(round(n * (0.55 + block * (k + 1))))
        va_start = int(round(n * (0.55 + block * k - val_span)))
        tr_end = va_start
        if tr_end < int(0.30 * n) or te_end - te_start < 10:
            continue
        model, cal = _fit_entry_model(arrays, tr_end, te_start)
        cfg = model._get_physics_config()
        val_candidates = _select_val_gates(model, X_e[tr_end:te_start], entry_rows[tr_end:te_start], cfg)
        best_val = val_candidates[0]
        te_probs = _entry_probs(model, X_e[te_start:te_end], cfg)
        te_sm = model.entry_ret_reg.predict(X_e[te_start:te_end])
        test_res = _eval_policy_on_split(
            te_probs,
            te_sm,
            entry_rows[te_start:te_end],
            model,
            best_val["conf_thr"],
            best_val["p_prof_thr"],
            best_val["min_exp_ret"],
            cfg,
            return_raw=True,
        )
        raw = test_res.pop("_raw")
        pooled_rets.extend(raw["taken_rets"])
        pooled_real += raw["n_real"]
        pooled_fold_rets.append(float(test_res["cum_return_pct"]))
        for key in pooled_gate:
            pooled_gate[key] += raw["gate_pass"][key]

        # Fixed production gates (config/physics.yaml) on the same unseen block.
        prod_res = _eval_policy_on_split(
            te_probs,
            te_sm,
            entry_rows[te_start:te_end],
            model,
            PRODUCTION_GATES["conf_thr"],
            PRODUCTION_GATES["p_prof_thr"],
            PRODUCTION_GATES["min_exp_ret"],
            cfg,
            return_raw=True,
        )
        prod_raw = prod_res.pop("_raw")
        prod_rets.extend(prod_raw["taken_rets"])
        prod_real += prod_raw["n_real"]
        prod_fold_rets.append(float(prod_res["cum_return_pct"]))
        for key in prod_gate:
            prod_gate[key] += prod_raw["gate_pass"][key]

        # Position head: same expanding train/val window, test on the fold block.
        p_tr = int(round(n_pos * tr_end / max(n, 1)))
        p_va = int(round(n_pos * te_start / max(n, 1)))
        p_te = int(round(n_pos * te_end / max(n, 1)))
        pos = _fit_and_eval_position_head(
            pos_rows, tr_end=p_tr, va_end=p_va, te_end=p_te, return_raw=True
        )
        raw_pos = pos.pop("_raw", None)
        if raw_pos is not None and len(raw_pos["y"]):
            pos_raws.append({"_raw": raw_pos})

        fold_reports.append(
            {
                "fold": k,
                "train_rows": tr_end,
                "val_rows": te_start - tr_end,
                "test_rows": te_end - te_start,
                "test_real_trades": raw["n_real"],
                "best_val_gates": {
                    "conf_thr": best_val["conf_thr"],
                    "p_prof_thr": best_val["p_prof_thr"],
                    "min_exp_ret": best_val["min_exp_ret"],
                },
                "profile_iso_max": cal.get("entry_prof_iso_max"),
                "entry_test": test_res,
                "production_gates_test": prod_res,
            }
        )

    pooled = _summarize_rets(
        pooled_rets,
        pooled_real,
        max(0, pooled_real - len(pooled_rets)),
        pooled_gate,
        float("nan"),
        float("nan"),
        float("nan"),
    )
    # Gate values are per-fold; drop the meaningless pooled placeholders.
    pooled.pop("conf_thr", None)
    pooled.pop("p_prof_thr", None)
    pooled.pop("min_exp_ret", None)
    pooled["fold_returns_pct"] = pooled_fold_rets
    position = _pool_position(pos_raws)
    prod_pooled = _summarize_rets(
        prod_rets,
        prod_real,
        max(0, prod_real - len(prod_rets)),
        prod_gate,
        PRODUCTION_GATES["conf_thr"],
        PRODUCTION_GATES["p_prof_thr"],
        PRODUCTION_GATES["min_exp_ret"],
    )
    prod_pooled["fold_returns_pct"] = prod_fold_rets
    return {
        "folds": fold_reports,
        "pooled": pooled,
        "pooled_position": position,
        "fold_count": len(fold_reports),
        "production_gates_pooled": prod_pooled,
        "production_gates_acceptance": _acceptance_report(prod_pooled, position),
        "acceptance": _acceptance_report(pooled, position),
    }


def run_timeframe(
    tf: int,
    trades: list[dict[str, Any]],
    pairlocks: list[dict[str, Any]],
    db_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cache_path = REPO_ROOT / "data" / f"ohlcv_cache_{corpus_cache_tag(db_specs)}_{tf}m.json"
    candles_map = fetch_or_load_candles(trades, cache_path, tf_override=tf)
    entry_rows, pos_rows = build_datasets(trades, pairlocks, candles_map, tf_override=tf)
    n_e = len(entry_rows)
    e_tr_end = int(0.70 * n_e)
    e_va_end = int(0.85 * n_e)

    arrays = _entry_arrays(entry_rows)
    X_e, _emp_e, y_e, _asset_ret_e, _risk_e, _prof_e = arrays
    model, e_cal = _fit_entry_model(arrays, e_tr_end, e_va_end)

    # 1. Optimize thresholds on VALIDATION split using DualObjectiveSGOHyperOptLoss (zero holdout leakage)
    cfg = model._get_physics_config()
    best_val = _select_val_gates(
        model, X_e[e_tr_end:e_va_end], entry_rows[e_tr_end:e_va_end], cfg
    )[0]

    # 2. Evaluate on UNSEEN final 15% HOLDOUT split
    X_te = X_e[e_va_end:]
    y_te = y_e[e_va_end:]
    te_rows = entry_rows[e_va_end:]
    te_probs = _entry_probs(model, X_te, cfg)
    te_sm = model.entry_ret_reg.predict(X_te)
    te_ece = expected_calibration_error(te_probs, y_te)
    te_acc = float(np.mean(np.argmax(te_probs, axis=1) == y_te))
    # Accuracy under the live dominant-direction rule (class 2 never wins).
    te_dom = np.array([_dominant_direction(p) for p in te_probs])
    te_dom_acc = float(np.mean(te_dom == y_te))

    real_te = [r["realized_ret"] for r in te_rows if r["kind"] == "real_trade"]
    holdout_at_val_opt = _eval_policy_on_split(
        te_probs,
        te_sm,
        te_rows,
        model,
        best_val["conf_thr"],
        best_val["p_prof_thr"],
        best_val["min_exp_ret"],
        cfg,
    )

    te_grid = [
        _eval_policy_on_split(te_probs, te_sm, te_rows, model, c_thr, p_thr, m_exp, cfg)
        for c_thr in CONF_THRESHOLDS
        for p_thr in PPROF_THRESHOLDS
        for m_exp in MIN_EXP_RETS
    ]
    te_grid.sort(key=lambda g: (g["grg_loss"], -g["cum_return_pct"]))

    # 3. Fit and evaluate the Position Head chronologically (same corpus).
    position = _fit_and_eval_position_head(pos_rows)

    single_split_acceptance = _acceptance_report(holdout_at_val_opt, position)

    # 4. Expanding-window walk-forward evaluation (larger pooled OOS sample).
    walk_forward = _walk_forward(entry_rows, pos_rows)
    acceptance = walk_forward["acceptance"]

    return {
        "timeframe": f"{tf}m",
        "entry_rows_total": n_e,
        "holdout_real_trades": len(real_te),
        "raw_win_rate": round(sum(1 for x in real_te if x > 0) / max(len(real_te), 1), 4),
        "raw_cum_return_pct": round(sum(real_te) * 100.0, 2),
        "raw_profit_factor": _profit_factor(real_te),
        "val_cal": e_cal,
        "holdout_acc": round(te_acc, 4),
        "holdout_dominant_direction_acc": round(te_dom_acc, 4),
        "holdout_ece": round(te_ece, 4),
        "best_val_grg": best_val,
        "holdout_at_val_grg_opt": holdout_at_val_opt,
        "holdout_best_grg": te_grid[0],
        "position_head": position,
        "acceptance": acceptance,
        "single_split_acceptance": single_split_acceptance,
        "walk_forward": walk_forward,
        "grid": te_grid,
        "policy": {
            "entry_direction": "dominant_directional_side",
            "round_trip_cost": ROUND_TRIP_FEE,
            "position_head": "fitted_and_evaluated_chronologically",
            "expected_return": (
                "first_principles" if cfg.entry_use_first_principles_exp_ret else "signed_move_proxy"
            ),
            "directional_logit_bias": float(cfg.entry_directional_logit_bias),
            "exp_ret_c_tp": float(cfg.entry_exp_ret_c_tp),
            "exp_ret_c_sl": float(cfg.entry_exp_ret_c_sl),
        },
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Sweep entry/exit gates across timeframes.")
    ap.add_argument(
        "--timeframes",
        default=",".join(str(tf) for tf in TIMEFRAMES),
        help="Comma-separated timeframes in minutes (default: 1,3,5,15).",
    )
    ap.add_argument(
        "--corpus",
        default="all",
        help="Corpus source(s): 'all' (default), 'binance', 'rotich', or a comma list.",
    )
    ap.add_argument(
        "--output",
        default=str(Path("data") / "experiments" / "grg_dual_objective_sweep.json"),
        help="Output JSON path (relative to the repo root).",
    )
    args = ap.parse_args()
    timeframes = [int(tf.strip()) for tf in args.timeframes.split(",") if tf.strip()]

    db_specs = corpus_db_specs(exchanges=parse_corpus_selection(args.corpus))

    t0 = time.perf_counter()
    trades, pairlocks = load_sqlite_corpus(db_specs)
    print(
        f"[grg-sweep] Loaded {len(trades)} trades; optimizing with "
        f"DualObjectiveSGOHyperOptLoss (grg); live-parity policy "
        f"(dominant direction, {ROUND_TRIP_FEE*10000:.1f} bps round trip)"
    )

    results: list[dict[str, Any]] = []
    for tf in timeframes:
        res = run_timeframe(tf, trades, pairlocks, db_specs)
        results.append(res)
        bv = res["best_val_grg"]
        ho = res["holdout_at_val_grg_opt"]
        pos = res["position_head"]
        if pos.get("available"):
            pos_txt = (
                f"pos: acc={pos['holdout_accuracy']:.3f} ece={pos['holdout_ece']:.3f} "
                f"exit_rate={pos['predicted_exit_rate']:.3f}"
            )
        else:
            pos_txt = f"pos: unavailable ({pos.get('reason')})"
        print(
            f"[{tf:>2}m] VAL-OPT (conf>={bv['conf_thr']:.2f}, p>={bv['p_prof_thr']:.2f}, exp>={bv['min_exp_ret']:.4f}) "
            f"val_loss={bv['grg_loss']:>8.2f} (n={bv['trades_taken']}, ret={bv['cum_return_pct']:+.2f}%) -> "
            f"UNSEEN HOLDOUT: n={ho['trades_taken']:>2} WR={ho['win_rate']*100:>5.1f}% "
            f"ret={ho['cum_return_pct']:>+6.2f}% PF={ho['profit_factor']:>4.2f} "
            f"grg_loss={ho['grg_loss']:>8.2f} (alpha_h={ho['alpha_health']:.3f}, decoup={ho['decoupling']:.3f})"
        )
        print(f"      {pos_txt}")
        wf = res["walk_forward"]["pooled"]
        wfp = res["walk_forward"]["pooled_position"]
        wfp_txt = (
            f"pos: acc={wfp['holdout_accuracy']:.3f} ece={wfp['holdout_ece']:.3f} "
            f"exit_rate={wfp['predicted_exit_rate']:.3f} (n={wfp['checkpoints_holdout']})"
            if wfp.get("available")
            else "pos: unavailable"
        )
        print(
            f"      WALK-FORWARD POOLED ({res['walk_forward']['fold_count']} folds): "
            f"n={wf['trades_taken']:>2} WR={wf['win_rate']*100:>5.1f}% "
            f"ret={wf['cum_return_pct']:>+7.2f}% PF={wf['profit_factor']:>4.2f} "
            f"DD={wf['max_dd_pct']:>5.2f}% | {wfp_txt}"
        )
        pg = res["walk_forward"]["production_gates_pooled"]
        print(
            f"      PRODUCTION GATES {PRODUCTION_GATES['conf_thr']:.2f}/"
            f"{PRODUCTION_GATES['p_prof_thr']:.2f}/{PRODUCTION_GATES['min_exp_ret']:.4f}: "
            f"n={pg['trades_taken']:>2} WR={pg['win_rate']*100:>5.1f}% "
            f"ret={pg['cum_return_pct']:>+7.2f}% PF={pg['profit_factor']:>4.2f} "
            f"(gates pass conf={pg['gate_pass_counts']['conf']} "
            f"pprof={pg['gate_pass_counts']['p_prof']} exp={pg['gate_pass_counts']['exp_ret']})"
        )
        verdict = (
            "ACCEPT"
            if res["walk_forward"]["production_gates_acceptance"]["all_passed"]
            else "REJECT"
        )
        failed = [
            c["name"]
            for c in res["walk_forward"]["production_gates_acceptance"]["checks"]
            if not c["passed"]
        ]
        prod_verdict = verdict
        tuned_verdict = "ACCEPT" if res["acceptance"]["all_passed"] else "REJECT"
        print(
            f"      production-gate verdict: {prod_verdict}"
            + (f" (failed: {', '.join(failed)})" if failed else "")
            + f" | tuned-gate verdict: {tuned_verdict}"
        )

    eligible = [
        r
        for r in results
        if r["walk_forward"]["production_gates_acceptance"]["all_passed"]
    ]
    print("-" * 72)
    if eligible:
        print(
            "Eligible candidates: "
            + ", ".join(f"{r['timeframe']}" for r in eligible)
            + " — review before any production swap."
        )
    else:
        print(
            "No candidate met the acceptance criteria; the production artifact "
            "MUST NOT be replaced."
        )
    print(
        "Note: cached data supports independent entry-threshold and "
        "position-checkpoint evaluation only — not a continuous multi-hour "
        "portfolio backtest."
    )

    out_path = REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "corpus": {
                    "specs": [
                        {
                            "exchange": s["exchange"],
                            "database": Path(s["path"]).name,
                            "strategy": s["strategy"],
                        }
                        for s in db_specs
                    ],
                    "trade_count": len(trades),
                },
                "policy": {
                    "entry_direction": "dominant_directional_side",
                    "round_trip_cost": ROUND_TRIP_FEE,
                    "per_timeframe": results[0]["policy"] if results else {},
                },
                "acceptance_criteria": ACCEPTANCE,
                "production_gates": PRODUCTION_GATES,
                "evaluation": (
                    "expanding-window walk-forward pooled over the last 45% "
                    "of the corpus, plus a single 70/15/15 split"
                ),
                "eligible_timeframes": [r["timeframe"] for r in eligible],
                "results": results,
            },
            indent=2,
        )
    )
    print(
        f"Saved GRG dual-objective sweep -> {out_path.relative_to(REPO_ROOT)} "
        f"({time.perf_counter() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
