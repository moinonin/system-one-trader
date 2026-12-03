#!/usr/bin/env python3
"""Check unrealized profit of open System 1 trades from SQLite + exchange tickers.

Reads the System 1 persistence schema (``src/system1/persistence/models.py``)
rather than the Freqtrade ``tradesv3`` schema. Defaults to the platform database
resolved from ``config/default.yaml`` (``data/system1.db``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BYBIT_TICKERS_URL = "https://api.bybit.com/v5/market/tickers?category=linear"
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
BINANCE_TICKERS_URL = "https://fapi.binance.com/fapi/v1/ticker/price"
GATE_TICKERS_URL = "https://api.gateio.ws/api/v4/futures/usdt/tickers"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO_ROOT / "data" / "system1.db"


def _base_coin(pair: str) -> str:
    return pair.split("/")[0]


def _pair_to_compact(pair: str) -> str:
    # "BTC/USDT:USDT" -> "BTCUSDT"
    return pair.split(":")[0].replace("/", "")


def _pair_to_underscore(pair: str) -> str:
    # "BTC/USDT:USDT" -> "BTC_USDT"
    return pair.split(":")[0].replace("/", "_")


def _fetch_exchange_prices(
    exchange: str, timeout: float = 5.0, symbols: list[str] | None = None
) -> tuple[str, dict[str, float]]:
    ex = (exchange or "bybit").lower()
    headers = {"User-Agent": "system1-pnl-check/1.0"}
    prices: dict[str, float] = {}

    if ex == "hyperliquid":
        body = json.dumps({"type": "allMids"}).encode("utf-8")
        req = urllib.request.Request(
            HYPERLIQUID_INFO_URL,
            data=body,
            headers={**headers, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for coin, mid in payload.items():
            try:
                val = float(mid)
                if val > 0:
                    prices[coin] = val
            except (TypeError, ValueError):
                pass
        return "hyperliquid", prices

    if ex == "binance":
        req = urllib.request.Request(BINANCE_TICKERS_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload:
            sym = item.get("symbol")
            raw = item.get("price")
            if sym and raw:
                try:
                    val = float(raw)
                    if val > 0:
                        prices[sym] = val
                except ValueError:
                    pass
        return "binance", prices

    if ex in ("gate", "gateio"):
        req = urllib.request.Request(GATE_TICKERS_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload:
            sym = item.get("contract")
            raw = item.get("last") or item.get("mark_price")
            if sym and raw:
                try:
                    val = float(raw)
                    if val > 0:
                        prices[sym] = val
                except ValueError:
                    pass
        return "gate", prices

    # Default: Bybit linear perpetuals
    req = urllib.request.Request(BYBIT_TICKERS_URL, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    for item in payload.get("result", {}).get("list", []):
        sym = item.get("symbol")
        last = item.get("lastPrice") or item.get("markPrice")
        if sym and last:
            try:
                val = float(last)
                if val > 0:
                    prices[sym] = val
            except ValueError:
                pass

    # The bulk ``category=linear`` response covers only USDT-margined
    # contracts.  USDC-margined perpetuals (``X/USDC:USDC`` -> legacy
    # ``XPERP`` ids) are absent from it but resolvable by explicit symbol
    # query; without this pass every USDC-pair position reports n/a.
    for pair in symbols or []:
        compact = _pair_to_compact(pair)
        if compact in prices or not compact.endswith("USDC"):
            continue
        base = _base_coin(pair)
        perp_id = f"{base}PERP"
        try:
            req = urllib.request.Request(
                f"{BYBIT_TICKERS_URL}&symbol={perp_id}", headers=headers
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for item in payload.get("result", {}).get("list", []):
                last = item.get("lastPrice") or item.get("markPrice")
                if item.get("symbol") and last:
                    val = float(last)
                    if val > 0:
                        prices[item["symbol"]] = val
        except Exception:
            # Leave the symbol unresolved; compute_snapshot falls back to the
            # loop's stored unrealized PnL for it.
            continue
    return "bybit", prices


def _lookup_price(exchange: str, pair: str, prices: dict[str, float]) -> float | None:
    ex = (exchange or "bybit").lower()
    if ex == "hyperliquid":
        return prices.get(_base_coin(pair))
    if ex in ("gate", "gateio"):
        return prices.get(_pair_to_underscore(pair))
    compact = prices.get(_pair_to_compact(pair))
    if compact is not None:
        return compact
    # USDC-margined Bybit perps use legacy ``XPERP`` ids (see
    # _fetch_exchange_prices); the unified symbol resolves through them.
    if pair.endswith("USDC:USDC"):
        return prices.get(f"{_base_coin(pair)}PERP")
    return None


def _load_trades(db_path: Path) -> tuple[list[dict], float, int]:
    """Load open and closed trades using the System 1 persistence schema."""
    if not db_path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    # Copy DB (+ WAL if present) to a local temp dir so a live engine writing to
    # the WAL-backed database is never blocked or partially observed.
    with tempfile.TemporaryDirectory(prefix="s1_pnl_") as tmpdir:
        tmp_db = Path(tmpdir) / db_path.name
        shutil.copy2(db_path, tmp_db)
        wal = db_path.with_name(db_path.name + "-wal")
        if wal.is_file():
            shutil.copy2(wal, Path(tmpdir) / wal.name)
        con = sqlite3.connect(str(tmp_db), timeout=5.0)
        con.row_factory = sqlite3.Row
        try:
            open_rows = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT id, exchange, symbol, strategy, timeframe, side, is_open,
                           entry_price, exit_price, quantity, stake_amount,
                           COALESCE(leverage, 1.0) AS leverage,
                           COALESCE(fees, 0.0) AS fees,
                           COALESCE(funding_fees, 0.0) AS funding_fees,
                           stop_loss, take_profit, unrealized_profit,
                           realized_profit, open_date, close_date, exit_reason,
                           trading_mode
                    FROM trades
                    WHERE is_open = 1
                    ORDER BY open_date ASC
                    """
                ).fetchall()
            ]
            closed = con.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(realized_profit), 0.0)
                FROM trades WHERE is_open = 0
                """
            ).fetchone()
            closed_count = int(closed[0] or 0)
            closed_pnl = float(closed[1] or 0.0)
        finally:
            con.close()
    return open_rows, closed_pnl, closed_count


def _age_str(open_date: str) -> str:
    try:
        dt = datetime.fromisoformat(str(open_date).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        mins = max(0, int((datetime.now(timezone.utc) - dt).total_seconds() // 60))
        if mins < 60:
            return f"{mins}m"
        return f"{mins // 60}h{mins % 60:02d}m"
    except Exception:
        return "?"


def _estimate_fees(
    trade: dict, entry_price: float, exit_price: float | None
) -> tuple[float, float]:
    """Split the recorded fee total into entry/exit legs when possible."""
    fees = float(trade.get("fees") or 0.0)
    if exit_price is None or entry_price <= 0:
        return fees, 0.0
    quantity = float(trade["quantity"])
    # The recorded fee is cumulative; entry fees were charged on the entry leg.
    entry_fee = min(fees, entry_price * quantity * 0.001)
    return entry_fee, max(0.0, fees - entry_fee)


def compute_snapshot(
    db_path: Path,
    *,
    offline: bool = False,
    fee_rate: float = 0.00055,
    price_source_override: str | None = None,
) -> dict:
    open_trades, closed_pnl, closed_count = _load_trades(db_path)
    exchange = str(open_trades[0].get("exchange") or "bybit").lower() if open_trades else "bybit"
    price_source = exchange
    exchange_prices: dict[str, float] = {}

    if not offline and open_trades:
        try:
            price_source, exchange_prices = _fetch_exchange_prices(
                exchange, symbols=[str(t["symbol"]) for t in open_trades]
            )
        except Exception:
            price_source = "unavailable"
    elif offline:
        price_source = "offline"
    if price_source_override:
        price_source = price_source_override

    rows = []
    total_stake = 0.0
    total_pnl_abs = 0.0
    long_pnl = 0.0
    short_pnl = 0.0
    long_n = 0
    short_n = 0

    for t in open_trades:
        symbol = str(t["symbol"])
        trade_ex = str(t.get("exchange") or exchange).lower()
        curr = _lookup_price(trade_ex, symbol, exchange_prices)

        entry_price = float(t["entry_price"])
        stake = float(t["stake_amount"])
        qty = float(t["quantity"])
        is_short = str(t["side"]).lower() == "short"
        lev = float(t["leverage"])
        funding = float(t.get("funding_fees") or 0.0)

        entry_fee, _exit_fee_recorded = _estimate_fees(t, entry_price, None)
        if curr is not None and entry_price > 0:
            gross = (entry_price - curr) * qty if is_short else (curr - entry_price) * qty
            exit_fee_est = curr * qty * fee_rate
            pnl_abs = gross - entry_fee - exit_fee_est + funding
            pnl_pct = (pnl_abs / stake * 100.0) if stake > 0 else 0.0
        else:
            # No live price (unresolved symbol, offline mode, or transient API
            # failure): fall back to the trading loop's persisted mark rather
            # than reporting 0.0 on an open position.
            pnl_abs = float(t.get("unrealized_profit") or 0.0)
            pnl_pct = (pnl_abs / stake * 100.0) if stake > 0 else 0.0

        total_stake += stake
        total_pnl_abs += pnl_abs
        if is_short:
            short_n += 1
            short_pnl += pnl_abs
        else:
            long_n += 1
            long_pnl += pnl_abs

        stop_loss = float(t["stop_loss"]) if t["stop_loss"] is not None else None
        take_profit = float(t["take_profit"]) if t["take_profit"] is not None else None
        if stop_loss is not None and curr is not None and curr > 0:
            sl_dist_pct = ((curr - stop_loss) / curr * 100.0) if not is_short else ((stop_loss - curr) / curr * 100.0)
        else:
            sl_dist_pct = None
        if take_profit is not None and curr is not None and curr > 0:
            tp_dist_pct = ((take_profit - curr) / curr * 100.0) if not is_short else ((curr - take_profit) / curr * 100.0)
        else:
            tp_dist_pct = None

        rows.append(
            {
                "id": str(t["id"]),
                "symbol": symbol,
                "side": "SHORT" if is_short else "LONG",
                "strategy": t.get("strategy"),
                "timeframe": t.get("timeframe"),
                "trading_mode": t.get("trading_mode"),
                "leverage": lev,
                "entry_price": entry_price,
                "current_rate": curr,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "sl_dist_pct": sl_dist_pct,
                "tp_dist_pct": tp_dist_pct,
                "stake": stake,
                "fees": float(t.get("fees") or 0.0),
                "pnl_abs": pnl_abs,
                "pnl_pct": pnl_pct,
                "age": _age_str(str(t["open_date"] or "")),
            }
        )

    rows.sort(key=lambda r: r["pnl_pct"], reverse=True)
    total_pnl_pct = (total_pnl_abs / total_stake * 100.0) if total_stake > 0 else 0.0
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "price_source": price_source,
        "open_count": len(rows),
        "long_count": long_n,
        "short_count": short_n,
        "total_stake": total_stake,
        "unrealized_pnl_abs": total_pnl_abs,
        "unrealized_pnl_pct": total_pnl_pct,
        "long_pnl_abs": long_pnl,
        "short_pnl_abs": short_pnl,
        "closed_count": closed_count,
        "closed_pnl_abs": closed_pnl,
        "trades": rows,
    }


def render_table(snap: dict, top: int | None = None) -> None:
    print(f"\n[{snap['timestamp']}] Open Trades: {snap['open_count']} "
          f"(Long: {snap['long_count']}, Short: {snap['short_count']}) | Prices: {snap['price_source']}")
    print(f"Total Stake: {snap['total_stake']:.2f} USDT | "
          f"Unrealized PnL: {snap['unrealized_pnl_abs']:+.4f} USDT ({snap['unrealized_pnl_pct']:+.2f}%) | "
          f"Long: {snap['long_pnl_abs']:+.4f} | Short: {snap['short_pnl_abs']:+.4f}")
    if snap["closed_count"]:
        print(f"Closed Trades: {snap['closed_count']} | Realized PnL: {snap['closed_pnl_abs']:+.4f} USDT")
    elif snap["closed_count"] == 0 and snap["open_count"] == 0:
        print("Closed Trades: 0 | Realized PnL: +0.0000 USDT")

    trades = snap["trades"]
    if not trades:
        print("No open trades.")
        return

    if top is not None and len(trades) > 2 * top:
        shown = trades[:top] + [None] + trades[-top:]
    else:
        shown = trades

    header = (
        f"{'ID':<8}  {'SYMBOL':<22} {'SIDE':<5} {'LEV':>4} {'ENTRY':>11} {'CURR':>11} "
        f"{'STOP_LOSS':>12} {'TP':>11} {'SL_DIST':>8} {'TP_DIST':>8} {'STAKE':>8} {'PNL USDT':>10} {'PNL %':>8} {'AGE':>6}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in shown:
        if r is None:
            print("  ...")
            continue
        curr_s = f"{r['current_rate']:.6g}" if r["current_rate"] is not None else "n/a"
        sl_s = f"{r['stop_loss']:.6g}" if r["stop_loss"] is not None else "n/a"
        tp_s = f"{r['take_profit']:.6g}" if r["take_profit"] is not None else "n/a"
        dist_s = f"{r['sl_dist_pct']:+.2f}%" if r["sl_dist_pct"] is not None else "n/a"
        tp_dist_s = f"{r['tp_dist_pct']:+.2f}%" if r["tp_dist_pct"] is not None else "n/a"
        print(
            f"{r['id'][:8]:<8}  {r['symbol']:<22} {r['side']:<5} {r['leverage']:>3.0f}x "
            f"{r['entry_price']:>11.6g} {curr_s:>11} {sl_s:>12} {tp_s:>11} {dist_s:>8} {tp_dist_s:>8} "
            f"{r['stake']:>8.2f} {r['pnl_abs']:>+10.4f} {r['pnl_pct']:>+7.2f}% {r['age']:>6}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check unrealized profit of open System 1 trades."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="System 1 SQLite database (default: data/system1.db).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live ticker lookups; use the last persisted mark price.",
    )
    parser.add_argument(
        "--fee-rate",
        type=float,
        default=0.00055,
        help="Taker fee rate used to estimate the exit leg (default: 0.00055).",
    )
    parser.add_argument("--top", type=int, default=None, help="Show only top N and bottom N trades.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    parser.add_argument("--watch", type=float, default=0.0, help="Refresh interval in seconds (0 = run once).")
    args = parser.parse_args()

    try:
        while True:
            snap = compute_snapshot(args.db, offline=args.offline, fee_rate=args.fee_rate)
            if args.as_json:
                print(json.dumps(snap, indent=2))
            else:
                render_table(snap, top=args.top)
            if args.watch <= 0:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
