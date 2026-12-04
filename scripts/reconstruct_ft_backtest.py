"""Reconstruct a Freqtrade-format ledger sqlite from a backtest-result export.

Sprint 20.1 (corpus generalization): calibration corpora may arrive as
Freqtrade backtest-result exports (zip or json, ``--export trades`` format)
instead of sqlite. This script rebuilds the sqlite schema the calibration
corpus loader (``build_and_calibrate_s1.load_sqlite_corpus``) and the Sprint 20
ledger adapter (``FreqtradeLedgerAdapter``) both consume:

- ``trades``: live-schema columns; ``timeframe`` stored as integer minutes;
  dates normalized to naive UTC strings; recorded fee costs derived from the
  exported rates; ``max_rate``/``min_rate`` copied for hold-time statistics
  only (never usable as entry features — point-in-time rule).
- ``orders``: per-fill rows keyed by ``ft_trade_id`` (entry slippage and
  fill-ratio statistics in the corpus loader).
- ``pairlocks``: empty table (the loader reads it unconditionally).

The recorded net (``profit_abs`` / ``close_profit_abs``) is copied verbatim so
``s1 backtest reconcile`` validates the reconstruction against the Sprint 20
replay identity: gross - fees + funding == recorded net.

Usage:
    python scripts/reconstruct_ft_backtest.py \
        --source data/archives/backtest-result-....zip \
        --out data/ledgers/trailing.sqlite \
        [--strategy Strategy313rl] [--exit-reason trailing_stop_loss] \
        [--exchange backtest]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import zipfile
from pathlib import Path

TRADES_COLUMNS = (
    # Live-schema subset: everything load_sqlite_corpus and
    # FreqtradeLedgerAdapter touch, plus identity/metadata columns.
    "id INTEGER PRIMARY KEY",
    "exchange TEXT",
    "pair TEXT",
    "strategy TEXT",
    "is_open INTEGER",
    "is_short INTEGER",
    "leverage REAL",
    "amount REAL",
    "open_rate REAL",
    "close_rate REAL",
    "fee_open REAL",
    "fee_close REAL",
    "fee_open_cost REAL",
    "fee_close_cost REAL",
    "funding_fees REAL",
    "close_profit REAL",
    "close_profit_abs REAL",
    "realized_profit REAL",
    "stake_amount REAL",
    "max_rate REAL",
    "min_rate REAL",
    "stop_loss_pct REAL",
    "exit_reason TEXT",
    "enter_tag TEXT",
    "timeframe INTEGER",
    "open_date TEXT",
    "close_date TEXT",
    "trade_duration INTEGER",
)

ORDERS_COLUMNS = (
    "id INTEGER PRIMARY KEY",
    "ft_trade_id INTEGER",
    "ft_order_side TEXT",
    "ft_is_entry INTEGER",
    "ft_order_tag TEXT",
    "side TEXT",
    "order_type TEXT",
    "price REAL",
    "average REAL",
    "amount REAL",
    "filled REAL",
)

_PAIRLOCKS_DDL = (
    "CREATE TABLE pairlocks (id INTEGER PRIMARY KEY, pair TEXT, "
    "lock_time TEXT, lock_end_time TEXT)"
)


def _naive_utc(value: str | None) -> str | None:
    """Freqtrade live-schema date format: naive UTC 'YYYY-MM-DD HH:MM:SS.ffffff'."""
    if not value:
        return None
    text = str(value).replace("T", " ").split("+")[0].strip()
    if "." not in text:
        text += ".000000"
    return text


def _tf_minutes(value) -> int:
    text = str(value or "15").strip().lower()
    if text.endswith("m"):
        text = text[:-1]
    return int(float(text))


def _load_result(source: Path) -> tuple[dict, dict]:
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = [n for n in zf.namelist() if n.endswith(".json") and "config" not in n
                     and "market_change" not in n and "wallet" not in n]
            if not names:
                raise ValueError(f"no backtest-result json inside {source.name}")
            with zf.open(names[0]) as fh:
                return json.load(fh), {}
    return json.loads(source.read_text(encoding="utf-8")), {}


def _create_schema(con: sqlite3.Connection) -> None:
    con.execute(f"CREATE TABLE trades ({', '.join(TRADES_COLUMNS)})")
    con.execute(f"CREATE TABLE orders ({', '.join(ORDERS_COLUMNS)})")
    con.execute(_PAIRLOCKS_DDL)


def reconstruct(
    *,
    source: Path,
    out: Path,
    exchange: str = "backtest",
    strategy: str | None = None,
    exit_reasons: list[str] | None = None,
    fee: float | None = None,
    timeframe: str | int | None = None,
) -> int:
    """Rebuild the ledger; returns the number of trades written.

    ``fee`` overrides the exported fee rate (e.g. ``0.0005`` for 5 bps) and
    re-derives the recorded net from the same path: gross - fees + funding.
    This is the counterfactual ledger — "what the SAME trades would have
    netted at the corrected cost".

    ``timeframe`` (e.g. "15m" or 15) overrides the per-trade timeframe; the
    backtest export does not carry it per trade, so it comes from the
    strategy-level setting by default.
    """
    payload, _ = _load_result(Path(source))
    strategies = payload.get("strategy", {})
    if strategy is None:
        if len(strategies) != 1:
            raise ValueError(f"multiple strategies {sorted(strategies)}; pass --strategy")
        strategy = next(iter(strategies))
    if strategy not in strategies:
        raise ValueError(f"strategy {strategy!r} not in export {sorted(strategies)}")
    strategy_tf = strategies[strategy].get("timeframe")
    default_tf = timeframe if timeframe is not None else strategy_tf
    trades = strategies[strategy].get("trades", [])
    if exit_reasons:
        wanted = set(exit_reasons)
        trades = [t for t in trades if t.get("exit_reason") in wanted]

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    con = sqlite3.connect(out)
    try:
        _create_schema(con)
        order_id = 0
        for tid, t in enumerate(trades, start=1):
            open_rate = float(t["open_rate"])
            close_rate = float(t["close_rate"])
            amount = float(t["amount"])
            timeframe = t.get("timeframe") or default_tf
            fee_open_rate = float(fee if fee is not None else t.get("fee_open") or 0.0)
            fee_close_rate = float(fee if fee is not None else t.get("fee_close") or 0.0)
            fee_open_cost = fee_open_rate * open_rate * amount
            fee_close_cost = fee_close_rate * close_rate * amount
            gross = (close_rate - open_rate) * amount
            if t.get("is_short"):
                gross = -gross
            funding = float(t.get("funding_fees") or 0.0)
            stake = float(t.get("stake_amount") or 0.0)
            if fee is not None:
                # Counterfactual: re-derive the recorded net from the same path
                # at the corrected cost.
                net = gross - fee_open_cost - fee_close_cost + funding
                ratio = (net / stake) if stake else float(t.get("profit_ratio") or 0.0)
            else:
                # Fidelity mode: copy the export's recorded net verbatim so
                # reconciliation can still surface ledger anomalies.
                net = float(t.get("profit_abs") or 0.0)
                ratio = float(t.get("profit_ratio") or 0.0)
            con.execute(
                f"INSERT INTO trades VALUES ({','.join('?' * len(TRADES_COLUMNS))})",
                (
                    tid, exchange, t["pair"], strategy,
                    int(bool(t.get("is_open", 0))),
                    int(bool(t.get("is_short", 0))),
                    float(t.get("leverage") or 1.0),
                    amount,
                    open_rate,
                    close_rate,
                    fee_open_rate,
                    fee_close_rate,
                    fee_open_cost,
                    fee_close_cost,
                    funding,
                    ratio,
                    net,
                    net,
                    float(t.get("stake_amount") or 0.0),
                    float(t.get("max_rate") or open_rate),
                    float(t.get("min_rate") or open_rate),
                    abs(float(t.get("stop_loss_ratio") or 0.0)),
                    t.get("exit_reason"),
                    t.get("enter_tag"),
                    _tf_minutes(timeframe),
                    _naive_utc(t.get("open_date")),
                    _naive_utc(t.get("close_date")),
                    int(t.get("trade_duration") or 0),
                ),
            )
            for o in t.get("orders", []):
                order_id += 1
                price = float(o.get("safe_price") or 0.0)
                con.execute(
                    f"INSERT INTO orders VALUES ({','.join('?' * len(ORDERS_COLUMNS))})",
                    (
                        order_id, tid, o.get("ft_order_side"),
                        int(bool(o.get("ft_is_entry", False))),
                        o.get("ft_order_tag"), o.get("ft_order_side"),
                        "market", price, price,
                        float(o.get("amount") or 0.0),
                        float(o.get("amount") or 0.0),
                    ),
                )
        con.commit()
    finally:
        con.close()
    return len(trades)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="backtest-result .zip or .json")
    ap.add_argument("--out", required=True, help="output ledger sqlite path")
    ap.add_argument("--strategy", default=None, help="strategy key in the export")
    ap.add_argument(
        "--exit-reason", action="append", dest="exit_reasons",
        help="keep only these exit reasons (repeatable; default: all)",
    )
    ap.add_argument("--exchange", default="backtest", help="exchange label for the ledger")
    ap.add_argument(
        "--fee", type=float, default=None,
        help="override the fee rate (ratio, e.g. 0.0005 for 5 bps) and re-derive net PnL",
    )
    ap.add_argument(
        "--timeframe", default=None,
        help="timeframe for all trades, e.g. 15m (defaults to the export's strategy-level timeframe)",
    )
    args = ap.parse_args()
    n = reconstruct(
        source=Path(args.source),
        out=Path(args.out),
        exchange=args.exchange,
        strategy=args.strategy,
        exit_reasons=args.exit_reasons,
        fee=args.fee,
        timeframe=args.timeframe,
    )
    print(f"reconstructed {n} trades -> {args.out}")


if __name__ == "__main__":
    main()
