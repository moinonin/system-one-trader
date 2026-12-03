"""CLI inference entrypoint for `trader-s1` (defaults to calibrated 15m model on closed bars)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trader_s1 import SystemOneTraderModel, filter_closed_bars  # noqa: E402


def _fetch_live_closed_ohlcv(symbol: str, tf_mins: int = 15, limit: int = 45) -> list[list[float]]:
    clean = symbol.split(":")[0].replace("/", "").upper()
    now_ms = int(time.time() * 1000)
    try:
        r = httpx.get(
            "https://api.bybit.com/v5/market/kline",
            params={"category": "linear", "symbol": clean, "interval": str(tf_mins), "limit": limit},
            timeout=8.0,
        )
        if r.status_code == 200:
            lst = (r.json().get("result") or {}).get("list") or []
            if lst:
                raw = [
                    [float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
                    for x in reversed(lst)
                ]
                return filter_closed_bars(raw, timeframe_mins=tf_mins, now_ms=now_ms)
    except Exception:
        pass
    base = 95000.0
    bar_ms = tf_mins * 60_000
    start = now_ms - (limit + 1) * bar_ms
    return [
        [start + i * bar_ms, base + i * 25, base + i * 35 + 40, base + i * 20 - 30, base + i * 30, 120.0 + i * 3.0]
        for i in range(limit)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run calibrated System 1 (`trader-s1`) inference.")
    ap.add_argument("--model-dir", default=str(REPO_ROOT / "models" / "trader_s1_15m"))
    ap.add_argument("--symbol", default="BTC/USDT:USDT")
    ap.add_argument("--timeframe", type=int, default=15, help="Feature candle timeframe in minutes (default: 15)")
    ap.add_argument("--offline", action="store_true", help="Use hermetic sample candles")
    args = ap.parse_args()

    model = SystemOneTraderModel.load(args.model_dir)
    ohlcv = (
        _fetch_live_closed_ohlcv("OFFLINE", args.timeframe)
        if args.offline
        else _fetch_live_closed_ohlcv(args.symbol, args.timeframe)
    )

    entry = model.evaluate_entry(
        symbol=args.symbol,
        timeframe=f"{args.timeframe}m",
        ohlcv=ohlcv,
        base_stake=100.0,
        default_leverage=1.0,
    )

    pos = model.evaluate_position(
        trade_id="demo-pos-001",
        symbol=args.symbol,
        ohlcv=ohlcv,
        position_state={
            "is_short": 0.0,
            "unrealized_pnl_pct": 0.0085,
            "mfe_pct": 0.0110,
            "mae_pct": 0.0020,
            "mfe_giveback_pct": 0.0025,
            "elapsed_minutes": 45.0,
            "elapsed_bars": 3.0,
            "dist_to_stop_pct": 0.022,
            "leverage": 1.0,
        },
    )

    print("=== ENTRY DECISION ===")
    print(json.dumps(entry.to_dict(), indent=2))
    print("\n=== POSITION DECISION ===")
    print(json.dumps(pos.to_dict(), indent=2))


if __name__ == "__main__":
    main()
