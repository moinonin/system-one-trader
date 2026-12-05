"""Walk-forward period-fold evaluation of the trader-s1 ENTRY GATE on the
backtest313b corpus (Strategy313rl bracket exits, 5.5 bps/side, 2021-2026).

Motivation: the single 70/15/15 holdout gate verdict rests on 12 trades.
This study refits the exact pipeline (same dataset builder, same model
recipe, same physics config copy at directional_logit_bias 0.0, same gate
thresholds logic) on expanding training windows and scores the gate's
REALIZED-net outcome (the non-circular companion) on each subsequent 6-month
test window. Empirical soft targets only — zero API cost.

Not a replacement for the full calibration: the exit head is not refit here;
this isolates entry-gate robustness across market periods.

Run:  .venv/bin/python rosolver_study/backtest313b_walkforward/run_walkforward.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

# Bias 0.0 copy — the corpus is near-balanced (1125 L / 1418 S). The artifact
# trained/evaluated at 0.0 must also RUN at 0.0.
os.environ.setdefault(
    "TRADER_S1_PHYSICS_CONFIG", str(REPO_ROOT / "data" / "physics_bias0_backtest313b.yaml")
)

import numpy as np  # noqa: E402

from build_and_calibrate_s1 import (  # noqa: E402
    ROUND_TRIP_FEE,
    _load_env,
    build_datasets,
    corpus_cache_tag,
    corpus_db_specs,
    distill_with_jev,
    fetch_or_load_candles,
    load_sqlite_corpus,
)
from trader_s1.model import SystemOneTraderModel, _softmax  # noqa: E402
from trader_s1.physics import (  # noqa: E402
    first_principles_excursion_bounds,
    first_principles_expected_return,
)

STUDY_DIR = Path(__file__).resolve().parent


def _ms(year: int, month: int) -> int:
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp() * 1000)


# Expanding-window folds: test windows of 6 months from 2023-01 (>= 2y of
# training data) through the corpus end (2026-08).
TEST_STARTS = [
    _ms(2023, 1),
    _ms(2023, 7),
    _ms(2024, 1),
    _ms(2024, 7),
    _ms(2025, 1),
    _ms(2025, 7),
    _ms(2026, 1),
    _ms(2026, 7),
]
TEST_ENDS = TEST_STARTS[1:] + [_ms(2026, 9)]
MIN_TRAIN_ROWS = 500


def _pf(vals: list[float]) -> float:
    gp = sum(v for v in vals if v > 0)
    gl = abs(sum(v for v in vals if v < 0))
    return round(gp / max(gl, 1e-6), 3)


def gate_fold(
    model: SystemOneTraderModel,
    X_te: np.ndarray,
    te_rows: list[dict],
    cfg,
) -> list[dict]:
    """The calibration script's holdout gate, verbatim, over one test window."""
    logits = model._entry_raw_logits(X_te)
    if cfg.entry_directional_logit_bias != 0.0:
        half_bias = 0.5 * float(cfg.entry_directional_logit_bias)
        logits = logits.copy()
        logits[:, 0] += half_bias
        logits[:, 1] -= half_bias
    probs = _softmax(logits, model.entry_temp)
    gated: list[dict] = []
    for local_i, r in enumerate(te_rows):
        if r["kind"] != "real_trade":
            continue
        p = probs[local_i]
        dir_idx = 0 if float(p[0]) >= float(p[1]) else 1
        conf = float(p[dir_idx])
        p_prof = float(model.entry_prof_iso.predict([1.0 - float(p[2])])[0])
        if cfg.entry_use_first_principles_exp_ret:
            feats = r["feat_summary"]
            atr = max(float(feats.get("atr_pct_14", 0.008)), 0.003)
            tf_mins = float(str(r["timeframe"]).rstrip("m"))
            stop_loss, take_profit = first_principles_excursion_bounds(
                atr_pct=atr,
                timeframe_mins=tf_mins,
                horizon_hr=cfg.entry_horizon_hr,
                cfg=cfg,
            )
            exp_ret = first_principles_expected_return(
                prob_profitable=p_prof,
                take_profit=take_profit,
                stop_loss=stop_loss,
                cfg=cfg,
            )
        else:
            signed_move = float(model.entry_ret_reg.predict(X_te[local_i].reshape(1, -1))[0])
            exp_ret = (
                max(signed_move - ROUND_TRIP_FEE, (p_prof - 0.46) * 0.03)
                if dir_idx == 0
                else max(-signed_move - ROUND_TRIP_FEE, (p_prof - 0.46) * 0.03)
            )
        if (
            conf >= model.entry_conf_threshold
            and p_prof >= model.entry_min_prob_profitable
            and exp_ret >= model.entry_min_expected_return
        ):
            pred_dir = 1.0 if dir_idx == 0 else -1.0
            gated.append(
                {
                    "ts": r["timestamp_ms"],
                    "pair": r["pair"],
                    "dir": "L" if dir_idx == 0 else "S",
                    # Same accounting as the script: realized = the trade's
                    # net outcome under the corpus exit policy, minus the
                    # 15 bps live round-trip cost.
                    "realized": float(pred_dir * float(r["realized_ret"]) - ROUND_TRIP_FEE),
                    "path": float(pred_dir * float(r["signed_asset_ret"]) - ROUND_TRIP_FEE),
                }
            )
    return gated


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--teacher",
        action="store_true",
        help="Blend Jev teacher soft targets (cached per row id; re-queries only "
        "uncached stratified rows, capped at 180 entry + 120 position).",
    )
    ap.add_argument(
        "--empirical-only",
        action="store_true",
        help="Bypass the Jev cache entirely (pure empirical soft targets). "
        "distill_with_jev blends cached teacher labels whenever the cache file "
        "exists, even with use_teacher=False — the only way to get a true "
        "no-teacher ablation is a cache path that does not exist.",
    )
    ap.add_argument(
        "--corpus",
        default="backtest313b",
        help="Registered exchange label of the corpus to validate "
        "(default: backtest313b; e.g. backtest313c for the third export).",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    db_specs = corpus_db_specs(None, {args.corpus})
    cache_suffix = corpus_cache_tag(db_specs)
    trades, pairlocks = load_sqlite_corpus(db_specs)
    candles_map = fetch_or_load_candles(
        trades, REPO_ROOT / "data" / f"ohlcv_cache_{cache_suffix}.json", tf_override=None
    )
    entry_rows, pos_rows = build_datasets(trades, pairlocks, candles_map)
    print(f"[data] {len(entry_rows)} entry rows, {len(pos_rows)} position rows")

    # Distill BEFORE sorting: the stratified query subset is deterministic over
    # the row order the single-split run used, so cached row ids are hit and no
    # new teacher queries fire. soft_e stays aligned to this order.
    if args.teacher:
        _load_env()
    jev_cache_path = (
        REPO_ROOT / "data" / "distill" / "_walkforward_empirical_only.json"
        if args.empirical_only
        else REPO_ROOT / "data" / "distill" / f"jev_cache_{cache_suffix}.json"
    )
    soft_e, _soft_p, _jev = distill_with_jev(
        entry_rows,
        pos_rows,
        jev_cache_path,
        use_teacher=args.teacher and not args.empirical_only,
    )
    order = sorted(range(len(entry_rows)), key=lambda i: entry_rows[i]["timestamp_ms"])
    entry_rows = [entry_rows[i] for i in order]
    soft_e = soft_e[order]

    X = np.array([r["x"] for r in entry_rows], dtype=np.float64)
    y = np.array([r["hard_y"] for r in entry_rows], dtype=np.int64)
    ret = np.array([r["signed_asset_ret"] for r in entry_rows], dtype=np.float64)
    risk = np.array([r["realized_risk"] for r in entry_rows], dtype=np.float64)
    prof = np.array([r["profitable"] for r in entry_rows], dtype=np.int64)

    cfg = SystemOneTraderModel()._get_physics_config()
    folds = []
    for ts, te in zip(TEST_STARTS, TEST_ENDS):
        train_idx = [i for i, r in enumerate(entry_rows) if r["timestamp_ms"] < ts]
        if len(train_idx) < MIN_TRAIN_ROWS:
            continue
        n_tr = int(0.85 * len(train_idx))  # last 15% of train = calibration val
        tr_idx, va_idx = train_idx[:n_tr], train_idx[n_tr:]
        test_idx = [i for i, r in enumerate(entry_rows) if ts <= r["timestamp_ms"] < te]

        model = SystemOneTraderModel()
        model.fit_entry(
            X[tr_idx], soft_e[tr_idx], y[tr_idx], ret[tr_idx], risk[tr_idx], prof[tr_idx],
            X[va_idx], y[va_idx], ret[va_idx], prof[va_idx],
            trade_side_val=np.ones(len(va_idx), dtype=np.float64),
        )
        gated = gate_fold(model, X[test_idx], [entry_rows[i] for i in test_idx], cfg)
        real_rets = [float(entry_rows[i]["realized_ret"]) for i in test_idx if entry_rows[i]["kind"] == "real_trade"]
        g_real = [g["realized"] for g in gated]
        g_path = [g["path"] for g in gated]
        folds.append(
            {
                "test_start": datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m"),
                "test_end": datetime.fromtimestamp(te / 1000, tz=timezone.utc).strftime("%Y-%m"),
                "n_train": len(tr_idx),
                "n_test_real": len(real_rets),
                "n_gated": len(gated),
                "gated_L": sum(1 for g in gated if g["dir"] == "L"),
                "gated_S": sum(1 for g in gated if g["dir"] == "S"),
                "conf_threshold": round(float(model.entry_conf_threshold), 3),
                "min_prob_profitable": round(float(model.entry_min_prob_profitable), 3),
                "raw_realized_cum_pct": round(sum(real_rets) * 100.0, 2),
                "gated_realized_cum_pct": round(sum(g_real) * 100.0, 2),
                "gated_realized_wr": round(sum(1 for v in g_real if v > 0) / max(len(g_real), 1), 3),
                "gated_realized_pf": _pf(g_real),
                "gated_path_cum_pct": round(sum(g_path) * 100.0, 2),
                "gated_path_pf": _pf(g_path),
                "gated_trades": gated,
            }
        )
        print(
            f"[fold {folds[-1]['test_start']}→{folds[-1]['test_end']}] "
            f"train={len(tr_idx)} test_real={len(real_rets)} gated={len(gated)} "
            f"(L/S {folds[-1]['gated_L']}/{folds[-1]['gated_S']}) "
            f"realized cum={folds[-1]['gated_realized_cum_pct']}% "
            f"pf={folds[-1]['gated_realized_pf']} thr_conf={folds[-1]['conf_threshold']}"
        )

    all_g = [g for f in folds for g in f.pop("gated_trades")]
    g_real = [g["realized"] for g in all_g]
    summary = {
        "corpus": args.corpus,
        "bias": float(cfg.entry_directional_logit_bias),
        "round_trip_cost": ROUND_TRIP_FEE,
        "teacher": bool(args.teacher),
        "empirical_only": bool(args.empirical_only),
        "n_folds": len(folds),
        "n_gated_total": len(all_g),
        "L_S_total": f"{sum(1 for g in all_g if g['dir'] == 'L')}/{sum(1 for g in all_g if g['dir'] == 'S')}",
        "realized_cum_pct_total": round(sum(g_real) * 100.0, 2),
        "realized_wr_total": round(sum(1 for v in g_real if v > 0) / max(len(g_real), 1), 3),
        "realized_pf_total": _pf(g_real),
        "folds_positive_realized": sum(1 for f in folds if f["gated_realized_cum_pct"] > 0),
        "median_gated_per_fold": sorted(f["n_gated"] for f in folds)[len(folds) // 2] if folds else 0,
        "folds": folds,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if args.empirical_only:
        variant = "empirical"
    elif args.teacher:
        variant = "teacher"
    else:
        variant = "cachedblend"
    out = STUDY_DIR / "results" / f"walkforward_{args.corpus}_{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2))
    print(f"[done] wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
