"""Compare the trader-s1 model artifacts over the same backtest window.

Runs the Tier B portfolio replay (``BacktestService.forecast``) for each
model artifact over the configured trading universe and prints a comparison
table. Each model runs under the physics it was calibrated with:

- trader_s1_15m (production), trailing_exp, trailing_mfe: live physics.yaml
  (directional_logit_bias 0.563 — fitted on the operator corpus);
- trader_s1_trailing_mfe_fee55: bias 0.0 (calibrated on the balanced
  Strategy313rl corpus via the TRADER_S1_PHYSICS_CONFIG override).

Usage:
    python scripts/run_model_comparison.py \
        --start 2026-11-04 --end 2026-12-04 [--timeframe 15m] [--stake 3807.69]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

MODELS: list[tuple[str, str, float | None]] = [
    # (label, artifact dir, directional_logit_bias override; None = live physics.yaml)
    ("trader_s1_15m (production)", "models/trader_s1_15m", None),
    ("trailing_exp (net, 50bps corpus)", "models/trader_s1_trailing_exp", None),
    ("trailing_mfe (mfe, 50bps corpus)", "models/trader_s1_trailing_mfe", None),
    ("trailing_mfe_fee55 (mfe, 5.5bps)", "models/trader_s1_trailing_mfe_fee55", 0.0),
]

LIVE_PHYSICS = REPO_ROOT / "config" / "physics.yaml"
BIAS0_PHYSICS = REPO_ROOT / "data" / "physics_bias0.yaml"


def _write_bias0_physics() -> Path:
    """A copy of the live physics.yaml with the directional bias neutralized.

    Written to data/ (gitignored); the LIVE physics.yaml is never modified —
    the calibration run reads the copy via TRADER_S1_PHYSICS_CONFIG.
    """
    text = LIVE_PHYSICS.read_text(encoding="utf-8")
    out = []
    for line in text.splitlines():
        if line.strip().startswith("directional_logit_bias:"):
            out.append("  directional_logit_bias: 0.0")
        else:
            out.append(line)
    BIAS0_PHYSICS.parent.mkdir(parents=True, exist_ok=True)
    BIAS0_PHYSICS.write_text("\n".join(out) + "\n", encoding="utf-8")
    return BIAS0_PHYSICS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2026-11-04")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--stake", type=float, default=None,
                    help="default: trading.default_stake from config")
    args = ap.parse_args()

    from system1.core.settings import load_settings
    from trader_s1.model import SystemOneTraderModel
    from system1.services.backtest_service import BacktestService

    settings = load_settings()
    symbols = list(settings.trading.symbols)
    stake = Decimal(str(args.stake if args.stake else settings.trading.default_stake))
    bias0_path = _write_bias0_physics()
    service = BacktestService()

    reports = []
    for label, artifact, bias in MODELS:
        if bias is None:
            os.environ.pop("TRADER_S1_PHYSICS_CONFIG", None)
        else:
            _write_bias0_physics()
            os.environ["TRADER_S1_PHYSICS_CONFIG"] = str(bias0_path)
        try:
            # The platform boundary: TraderS1Adapter wraps the model-package
            # artifact and converts decisions to the platform contracts the
            # engine/inference assert on (same path the CLI registry uses).
            from system1.models import TraderS1Adapter

            model = TraderS1Adapter(Path(artifact)).load()
        except Exception as exc:
            print(f"[skip] {label}: cannot load {artifact}: {exc}")
            continue
        t0 = time.perf_counter()
        payload = service.forecast(
            model=model,
            symbols=symbols,
            timeframe=args.timeframe,
            start=args.start,
            end=args.end,
            stake=stake,
            leverage=Decimal("1"),
        )
        elapsed = time.perf_counter() - t0
        m = payload["metrics"]
        reports.append(
            {
                "label": label,
                "artifact": artifact,
                "bias": bias,
                "trades": m["total_trades"],
                "win_rate": m["win_rate"],
                "net_profit": str(m["net_profit"]),
                "profit_factor": m["profit_factor"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "total_fees": str(m["total_fees"]),
                "total_funding": str(m["total_funding"]),
                "long_trades": m["long_performance"].get("trades", 0),
                "short_trades": m["short_performance"].get("trades", 0),
                "elapsed_sec": round(elapsed, 1),
            }
        )
        print(
            f"[done] {label}: {m['total_trades']} trades | net {m['net_profit']} | "
            f"WR {m['win_rate']:.1%} | PF {m['profit_factor']:.2f} ({elapsed:.0f}s)"
        )

    os.environ.pop("TRADER_S1_PHYSICS_CONFIG", None)

    print(f"\n=== MODEL COMPARISON — {len(symbols)} assets, {args.timeframe}, "
          f"{args.start} -> {args.end}, stake {stake} ===")
    hdr = f"{'model':<36}{'trades':>7}{'WR':>8}{'net':>12}{'PF':>7}{'maxDD%':>8}{'fees':>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in reports:
        print(
            f"{r['label']:<36}{r['trades']:>7}{r['win_rate']:>8.1%}"
            f"{r['net_profit']:>12}{r['profit_factor']:>7.2f}"
            f"{r['max_drawdown_pct']:>8.2f}{r['total_fees']:>10}"
        )
    if not reports:
        print("no model produced a report")

    out = REPO_ROOT / "data" / "model_comparison_last.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"window": [args.start, args.end], "symbols": symbols, "stake": str(stake),
             "reports": reports},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
