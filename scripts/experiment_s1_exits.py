"""Sprint 20.1 exit-policy experiment: S1 position head vs corpus trailing stop.

Operator hypothesis: Strategy313rl's entries were right; the trailing-stop
offsets were wrong (trades ran to +8% and round-tripped into losses). This
experiment isolates the exit-policy variable — the SAME entries under three
exit policies, one cost model:

- ``baseline``: hold to the corpus's own close (the trailing stop's exit).
- ``s1_head``: the calibrated position head decides HOLD/EXIT/REDUCE at every
  in-hold closed bar (REDUCE books half; INCREASE is ignored — exits only).
- ``trail``: mechanical trailing exit at ``exit_giveback`` giveback from the
  running favorable extreme (the counterfactual from the MFE analysis).

All returns are entry-relative and net of ONE round-trip fee (15 bps live
cost model) regardless of exit count — keeping the three arms comparable.
Point-in-time: every decision sees only bars closed up to it.

CLI:
    python scripts/experiment_s1_exits.py \
        --model models/trader_s1_trailing_mfe --corpus backtest313 \
        [--timeframe 15] [--holdout-only] [--exit-giveback 0.01] [--limit 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))


def simulate_exit_policies(
    bars: list[list[float]],
    *,
    entry_px: float,
    is_short: bool,
    stop_loss_pct: float,
    leverage: float,
    open_ms: int,
    close_ms: int,
    ctx: dict[str, Any],
    position_head: Callable[[dict[str, Any], list[list[float]]], str],
    round_trip_fee: float = 0.0015,
    exit_giveback: float = 0.01,
    state_fee_pad: float = 0.001,
    pre_bars: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Price three exit policies over one trade's in-hold bars.

    ``bars`` are strictly in-hold closed candles [ts, o, h, l, c, v]. ``pre_bars``
    are the closed candles BEFORE entry (feature history). The head callable
    receives ``(position_state, upto_bars)`` where ``upto_bars`` is the FULL
    history (pre-entry + in-hold) up to the current closed bar — exactly the
    window ``build_datasets`` checkpoints see — and returns one of HOLD / EXIT
    / REDUCE_POSITION / INCREASE_POSITION. Returns per-policy net returns
    (entry-relative, fee-adjusted) plus exit diagnostics.
    """
    pre = list(pre_bars or [])
    direction = -1.0 if is_short else 1.0
    run_hi = run_lo = entry_px
    prev_hi = prev_lo = entry_px  # extremes BEFORE the current bar: the trail
    booked = 0.0                  # level must not be set by the current bar's
    qty = 1.0                     # own wick (point-in-time for the trail too)
    trail_exit: tuple[int, float] | None = None
    s1_exit_bar: int | None = None
    s1_action: str | None = None

    for i, bar in enumerate(bars):
        high, low, close = float(bar[2]), float(bar[3]), float(bar[4])
        prev_hi, prev_lo = run_hi, run_lo
        run_hi, run_lo = max(run_hi, high), min(run_lo, low)
        upnl = (close - entry_px) / entry_px * direction
        if is_short:
            mfe = max(0.0, (entry_px - run_lo) / entry_px)
            mae = max(0.0, (run_hi - entry_px) / entry_px)
        else:
            mfe = max(0.0, (run_hi - entry_px) / entry_px)
            mae = max(0.0, (entry_px - run_lo) / entry_px)

        # ---- mechanical trail: ratchet 1% behind the PRIOR favorable extreme ----
        if trail_exit is None:
            if is_short and prev_lo < entry_px:
                level = prev_lo * (1 + exit_giveback)
                if close >= level:
                    trail_exit = (i, close)
            elif not is_short and prev_hi > entry_px:
                level = prev_hi * (1 - exit_giveback)
                if close <= level:
                    trail_exit = (i, close)

        # ---- S1 position head (sees only bars closed up to now) ----
        # Note: the trail arm keeps running independently after the S1 arm
        # exits — the three policies are simulated side by side, not stacked.
        if s1_exit_bar is None and qty > 0:
            giveback = max(0.0, mfe - max(upnl, 0.0))
            elapsed_m = max(1.0, (int(bar[0]) + 15 * 60_000 - open_ms) / 60_000.0)
            pos_state = {
                "is_short": float(is_short),
                "unrealized_pnl_pct": float(upnl - state_fee_pad),
                "mfe_pct": float(mfe),
                "mae_pct": float(mae),
                "mfe_giveback_pct": float(giveback),
                "elapsed_minutes": float(elapsed_m),
                "elapsed_bars": float(i + 1),
                "dist_to_stop_pct": float(max(0.001, stop_loss_pct + upnl)),
                "leverage": float(leverage),
                "entry_slippage_bps": 0.0,
                "partial_fill_ratio": 1.0,
            }
            action = str(position_head(pos_state, pre + bars[: i + 1]))
            if action in ("EXIT", "REDUCE_POSITION"):
                s1_exit_bar = i
                s1_action = action
                fraction = 1.0 if action == "EXIT" else 0.5
                booked += (close - entry_px) / entry_px * direction * fraction
                qty -= fraction

    # natural end: the remainder closes at the corpus's final in-hold close
    final_px = float(bars[-1][4])
    if qty > 0:
        booked += (final_px - entry_px) / entry_px * direction * qty

    base_ret = (final_px - entry_px) / entry_px * direction - round_trip_fee
    if trail_exit is not None:
        trail_ret = (trail_exit[1] - entry_px) / entry_px * direction - round_trip_fee
    else:
        trail_ret = base_ret
    s1_ret = booked - round_trip_fee

    return {
        "baseline_ret": base_ret,
        "trail_ret": trail_ret,
        "trail_exit_bar": trail_exit[0] if trail_exit else None,
        "s1_ret": s1_ret,
        "s1_exit_bar": s1_exit_bar,
        "s1_action": s1_action,
        "mfe_pct": max(0.0, (run_hi - entry_px) / entry_px * (1.0 if not is_short else 0.0)
                       + (0.0 if not is_short else (entry_px - run_lo) / entry_px)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/trader_s1_trailing_mfe")
    ap.add_argument("--corpus", default="backtest313")
    ap.add_argument("--timeframe", type=int, default=15)
    ap.add_argument("--exit-giveback", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="cap trades (0 = all holdout)")
    args = ap.parse_args()

    from system1.core.settings import load_settings
    from system1.persistence.database import Database
    from system1.market_data.candles import CandleService
    from system1.market_data.storage import build_store
    from trader_s1.model import SystemOneTraderModel
    from scripts.build_and_calibrate_s1 import (
        _rolling_context,
        corpus_db_specs,
        fetch_or_load_candles,
        load_sqlite_corpus,
    )

    specs = corpus_db_specs(None, {args.corpus} if args.corpus != "all" else None)
    trades, pairlocks = load_sqlite_corpus(specs)
    settings = load_settings()
    database = Database(settings.database.url)
    _ = CandleService(build_store(database))  # parity with the calibration path
    candles_map = fetch_or_load_candles(
        trades,
        REPO_ROOT / "data" / f"ohlcv_cache_{args.corpus}strategy313rl_{args.timeframe}m.json",
        tf_override=args.timeframe,
    )

    model = SystemOneTraderModel.load(Path(args.model))
    bar_ms = args.timeframe * 60_000

    # holdout = last 15% chronologically (matches the calibration split)
    trades.sort(key=lambda t: t["open_ms"])
    start = int(0.85 * len(trades))
    holdout = trades[start:]
    if args.limit:
        holdout = holdout[: args.limit]
    print(f"[holdout] {len(holdout)} trades (of {len(trades)} corpus)")

    def make_head(tr: dict[str, Any], ctx: dict[str, Any]):
        def head(state: dict[str, Any], upto: list[list[float]]) -> str:
            decision = model.evaluate_position(
                f"exp-{tr['uid']}", tr["symbol"], upto, state, context=ctx
            )
            return str(decision.action)

        return head

    rows: list[dict[str, Any]] = []
    for tr in holdout:
        kl = candles_map.get(tr["uid"])
        if not kl:
            continue
        during = [c for c in kl if tr["open_ms"] < c[0] + bar_ms <= tr["close_ms"]]
        if len(during) < 3:
            continue
        idx = trades.index(tr)
        closed_before = [t for t in trades[:idx] if t["close_ms"] < tr["open_ms"]]
        ctx = _rolling_context(closed_before, tr["pair"], tr["open_ms"], args.timeframe, pairlocks)
        res = simulate_exit_policies(
            during,
            entry_px=tr["open_rate"],
            is_short=bool(tr["is_short"]),
            stop_loss_pct=tr["stop_loss_pct"],
            leverage=tr["leverage"],
            open_ms=tr["open_ms"],
            close_ms=tr["close_ms"],
            ctx=ctx,
            position_head=make_head(tr, ctx),
            round_trip_fee=0.0015,
            exit_giveback=args.exit_giveback,
            # The head's feature window = full history up to each bar,
            # exactly like the calibration checkpoints.
            pre_bars=[c for c in kl if c[0] + bar_ms <= tr["open_ms"]],
        )
        rows.append(
            {
                "uid": tr["uid"],
                "pair": tr["pair"],
                "is_short": tr["is_short"],
                "net_ret": tr["close_profit"],
                **res,
            }
        )

    def _pf(vals: list[float]) -> float:
        gp = sum(v for v in vals if v > 0)
        gl = abs(sum(v for v in vals if v < 0))
        return gp / max(gl, 1e-9)

    print(f"\n=== EXIT-POLICY EXPERIMENT ({len(rows)} holdout trades, "
          f"cost {0.15:.2f}% round trip, {args.timeframe}m bars) ===")
    for key, label in (
        ("baseline_ret", "corpus trailing (313)"),
        ("s1_ret", "S1 position head"),
        ("trail_ret", f"mechanical {args.exit_giveback:.0%} trail"),
    ):
        vals = [r[key] for r in rows]
        wins = sum(1 for v in vals if v > 0)
        print(
            f"{label:>28}: n={len(vals)} | WR {wins / len(vals):5.1%} | "
            f"sum {sum(vals) * 100:9.2f}% | avg {sum(vals) / len(vals) * 100:6.3f}%/trade | "
            f"PF {_pf(vals):.3f}"
        )
    s1_exits = sum(1 for r in rows if r["s1_exit_bar"] is not None)
    print(f"[head activity] exited early on {s1_exits}/{len(rows)} trades "
          f"({s1_exits / len(rows):.1%}); the rest ran to the natural close")


if __name__ == "__main__":
    main()
