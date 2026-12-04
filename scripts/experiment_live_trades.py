"""Sprint 20.1: replay the LIVE trader's closed trades through the new model.

The live trader-s1 has generated 23 closed trades (2026-12-03/04). This
experiment asks two questions of the best experimental artifact
(models/trader_s1_trailing_mfe_fee55, trained on the Strategy313rl
trailing-stop corpus at 5.5 bps/side, bias 0.0):

1. **Entry gate transfer** — would the new model's entry head have TAKEN each
   live entry? (evaluate_entry on the strictly pre-entry candle window, gated
   by the artifact's tuned thresholds.)
2. **Exit policy on live trades** — with the same entries, does the S1
   position head's exit beat what the live loop actually did?

All in-hold decisions see only bars closed up to the decision point
(point-in-time). The live physics bias is neutralized via
TRADER_S1_PHYSICS_CONFIG (the live physics.yaml keeps 0.563 for the running
trader). Read-only against data/system1.db.

Usage:
    python scripts/experiment_live_trades.py \
        --model models/trader_s1_trailing_mfe_fee55 [--limit 0]
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

BAR_MS = 15 * 60_000
ROUND_TRIP_FEE = 0.0015


def _live_trades(db_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT * FROM trades WHERE is_open = 0 AND close_date IS NOT NULL "
        "AND exit_price IS NOT NULL ORDER BY open_date"
    ).fetchall()
    locks = []
    try:
        for r in con.execute("SELECT symbol, until FROM pairlocks"):
            if r["until"] is None:
                continue
            try:
                locks.append(
                    {"pair": r["symbol"], "start_ms": 0, "end_ms": int(r["until"])}
                )
            except (TypeError, ValueError):
                continue
    except sqlite3.OperationalError:
        pass  # no pairlocks table / empty ledger
    con.close()
    from scripts.build_and_calibrate_s1 import _parse_ts_ms

    out = []
    for r in rows:
        open_ms = _parse_ts_ms(r["open_date"])
        close_ms = _parse_ts_ms(r["close_date"])
        entry = float(r["entry_price"])
        stop = float(r["stop_loss"]) if r["stop_loss"] is not None else None
        stop_pct = abs(stop - entry) / entry if stop else 0.35
        out.append(
            {
                "uid": f"live_{r['id']}",
                "trade_id": r["id"],
                "exchange": (r["exchange"] or "bybit").lower(),
                "pair": r["symbol"],
                "symbol": r["symbol"],
                "is_short": int(r["side"] == "short"),
                "open_rate": entry,
                "close_rate": float(r["exit_price"]),
                # corpus-loader compatibility: _rolling_context reads close_profit
                "close_profit": float(r["realized_profit"] or 0.0)
                / max(float(r["stake_amount"] or 100.0), 1e-9),
                "realized_profit": float(r["realized_profit"] or 0.0),
                # live ledger doesn't store realized entry slippage per trade;
                # use the loader's fallback (1.5 bps) like order-less corpora
                "entry_slippage_bps": 1.5,
                "partial_fill_ratio": 1.0,
                "stake_amount": float(r["stake_amount"] or 100.0),
                "leverage": float(r["leverage"] or 1.0),
                "stop_loss_pct": stop_pct,
                "open_ms": open_ms,
                "close_ms": close_ms,
                "timeframe": 15,
            }
        )
    return out, locks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/trader_s1_trailing_mfe_fee55")
    ap.add_argument("--db", default=str(REPO_ROOT / "data" / "system1.db"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from trader_s1.model import SystemOneTraderModel
    from scripts.build_and_calibrate_s1 import _rolling_context, _fetch_klines_one
    from scripts.experiment_s1_exits import simulate_exit_policies

    model = SystemOneTraderModel.load(Path(args.model))
    cfg = model._get_physics_config()
    meta = model.metadata or {}
    # The artifact's gate thresholds come from the calibration's gate tuning
    # (saved in metadata), not from PhysicsConfig.
    gate_conf = float(meta.get("entry_conf_threshold", 0.40))
    gate_p_prof = float(meta.get("entry_min_prob_profitable", 0.15))
    gate_exp_ret = float(meta.get("entry_min_expected_return", -0.002))
    print(
        f"[model] {Path(args.model).name} | conf_threshold {gate_conf} | "
        f"min_p_prof {gate_p_prof} | min_exp_ret {gate_exp_ret} | "
        f"bias {cfg.entry_directional_logit_bias} | round_trip {cfg.round_trip_fee_pct}"
    )

    import ccxt

    ex = ccxt.bybit({"enableRateLimit": True})
    ex.load_markets()

    def fetch_window(symbol: str, start_ms: int, end_ms: int) -> list[list[float]]:
        since = start_ms - 45 * BAR_MS
        bars = ex.fetch_ohlcv(symbol, "15m", since=since, limit=200)
        return [b for b in bars if start_ms - 45 * BAR_MS <= int(b[0]) <= end_ms]

    trades, locks = _live_trades(args.db)
    if args.limit:
        trades = trades[: args.limit]
    print(f"[live] {len(trades)} closed trades")

    # pairlocks table stores ms ints already (platform-managed)
    pl_rows = [
        {"pair": lk["pair"], "start_ms": int(lk["start_ms"]), "end_ms": int(lk["end_ms"])}
        for lk in locks
        if lk["start_ms"] is not None
    ]

    trade_dicts = sorted(trades, key=lambda t: t["open_ms"])
    results: list[dict[str, Any]] = []
    for tr in trade_dicts:
        kl_all = fetch_window(tr["symbol"], tr["open_ms"], tr["close_ms"])
        pre = [c for c in kl_all if c[0] + BAR_MS <= tr["open_ms"]]
        during = [c for c in kl_all if tr["open_ms"] < c[0] + BAR_MS <= tr["close_ms"]]
        if len(pre) < 8 or len(during) < 1:
            print(f"[skip] {tr['uid']} {tr['pair']}: pre={len(pre)} during={len(during)}")
            continue

        idx = trade_dicts.index(tr)
        closed_before = [t for t in trade_dicts[:idx] if t["close_ms"] < tr["open_ms"]]
        ctx = _rolling_context(closed_before, tr["pair"], tr["open_ms"], 15, pl_rows)

        # --- entry gate (new model, artifact thresholds) ---
        decision = model.evaluate_entry(
            tr["symbol"], "15m", pre,
            context={"timeframe_mins": 15.0},
            base_stake=float(tr["stake_amount"]),
            default_leverage=float(tr["leverage"]),
        )
        gate_taken = (
            decision.action != "DO_NOTHING"
            and float(decision.confidence) >= gate_conf
            and float(decision.expected_return) >= gate_exp_ret
        )

        # --- exit policy simulation (S1 head vs actual) ---
        def head(state: dict[str, Any], upto: list[list[float]], _tr=tr, _ctx=ctx) -> str:
            decision = model.evaluate_position(
                f"exp-{_tr['uid']}", _tr["symbol"], upto, state, context=_ctx
            )
            return str(decision.action)

        sim = simulate_exit_policies(
            during,
            entry_px=tr["open_rate"],
            is_short=bool(tr["is_short"]),
            stop_loss_pct=tr["stop_loss_pct"],
            leverage=tr["leverage"],
            open_ms=tr["open_ms"],
            close_ms=tr["close_ms"],
            ctx=ctx,
            position_head=head,
            round_trip_fee=ROUND_TRIP_FEE,
            pre_bars=pre,
        )
        actual_ret = tr["realized_profit"] / max(tr["stake_amount"], 1e-9)
        results.append(
            {
                **tr,
                "gate": "TAKE" if gate_taken else "SKIP",
                "gate_action": decision.action,
                "gate_conf": float(decision.confidence),
                "actual_ret": actual_ret,
                **sim,
            }
        )

    def _pf(vals):
        gp = sum(v for v in vals if v > 0)
        gl = abs(sum(v for v in vals if v < 0))
        return gp / max(gl, 1e-9)

    print(f"\n=== LIVE-TRADE REPLAY ({len(results)} trades, new model "
          f"{Path(args.model).name}) ===")
    print(f"{'uid':<10}{'pair':<18}{'side':<7}{'gate':<6}{'act%':>8}{'s1%':>8}{'trail%':>8}")
    for r in results:
        print(
            f"{r['uid']:<10}{r['pair']:<18}{'S' if r['is_short'] else 'L':<7}"
            f"{r['gate']:<6}{r['actual_ret']*100:>8.3f}{r['s1_ret']*100:>8.3f}"
            f"{r['trail_ret']*100:>8.3f}"
        )

    actual = [r["actual_ret"] for r in results]
    s1 = [r["s1_ret"] for r in results]
    gated_actual = [r["actual_ret"] for r in results if r["gate"] == "TAKE"]
    print("\n--- aggregates ---")
    print(f"live exits (actual):   n={len(actual)} | WR "
          f"{sum(1 for v in actual if v > 0)/len(actual):5.1%} | sum {sum(actual)*100:8.2f}% | "
          f"avg {sum(actual)/len(actual)*100:6.3f}%/trade | PF {_pf(actual):.3f}")
    print(f"S1 head exits:         n={len(s1)} | WR "
          f"{sum(1 for v in s1 if v > 0)/len(s1):5.1%} | sum {sum(s1)*100:8.2f}% | "
          f"avg {sum(s1)/len(s1)*100:6.3f}%/trade | PF {_pf(s1):.3f}")
    if gated_actual:
        print(f"gated subset actual:   n={len(gated_actual)} | WR "
              f"{sum(1 for v in gated_actual if v > 0)/len(gated_actual):5.1%} | "
              f"sum {sum(gated_actual)*100:8.2f}% | PF {_pf(gated_actual):.3f}")
    else:
        print("gated subset: the new model would have taken NONE of the live entries")
    s1_exits = sum(1 for r in results if r["s1_exit_bar"] is not None)
    print(f"[head activity] early exits on {s1_exits}/{len(results)} trades")


if __name__ == "__main__":
    main()
