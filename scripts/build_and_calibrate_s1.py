"""End-to-end dataset builder, live TypeSafe Jev teacher distillation,
chronological calibration, and holdout benchmark for `trader-s1`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trader_s1.features import build_entry_vector, build_position_vector  # noqa: E402
from trader_s1.jev_teacher import JevTeacherClient  # noqa: E402
from trader_s1.model import (  # noqa: E402
    ENTRY_CLASSES,
    POSITION_CLASSES,
    SystemOneTraderModel,
    _softmax,
    expected_calibration_error,
)
from trader_s1.physics import (  # noqa: E402
    first_principles_excursion_bounds,
    first_principles_expected_return,
)

# Actual paper/live round-trip execution cost from ``config/default.yaml``:
#   paper.taker_fee   = 0.00055  (5.5 bps per side)
#   paper.slippage_bps = 2       (2 bps per side)
#   => 2 * (5.5 + 2) = 15 bps = 0.0015
ROUND_TRIP_FEE: float = 0.0015


def _load_env() -> None:
    candidates = [
        REPO_ROOT / ".env",
        REPO_ROOT.parent / "dolymarket" / ".env",
        REPO_ROOT.parent / "ai" / "githeri" / ".env",
    ]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _parse_ts_ms(dt_str: str) -> int:
    clean = dt_str.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _pair_to_symbol(pair: str) -> str:
    # e.g. 'INJ/USDT:USDT' -> 'INJUSDT'
    base_quote = pair.split(":")[0]
    return base_quote.replace("/", "").upper()


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _rel_to_repo(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _rows_checksum(rows: list[dict[str, Any]]) -> str:
    """Deterministic digest of a dataset row list (ids, labels, targets, features)."""
    h = hashlib.sha256()
    for r in rows:
        payload = {k: v for k, v in r.items() if k != "x"}
        h.update(json.dumps(payload, sort_keys=True, default=str).encode())
        h.update(np.asarray(r["x"], dtype=np.float64).tobytes())
    return h.hexdigest()


def _git_sha() -> str | None:
    """HEAD sha, suffixed '-dirty' when the worktree has uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
        if sha.returncode != 0:
            return None
        head = sha.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
        return head + ("-dirty" if dirty.returncode == 0 and dirty.stdout.strip() else "")
    except (OSError, subprocess.TimeoutExpired):
        return None


def build_provenance(
    *,
    db_specs: list[dict[str, Any]],
    cache_path: Path,
    candles_map: dict[str, list[list[float]]],
    entry_rows: list[dict[str, Any]],
    pos_rows: list[dict[str, Any]],
    jev_cache_path: Path,
    jev_stats: dict[str, Any],
    tf_override: int | None,
    entry_label_mode: str,
    tp_barrier: float,
    sl_barrier: float,
    physics_path: Path,
    physics_bias: float,
    use_teacher: bool,
) -> dict[str, Any]:
    """Everything needed to reproduce (or audit) this exact artifact."""
    import sklearn

    resolved_physics = Path(
        os.environ.get("TRADER_S1_PHYSICS_CONFIG") or (REPO_ROOT / "config" / "physics.yaml")
    )
    return {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "python_version": platform.python_version(),
        "libraries": {"numpy": np.__version__, "sklearn": sklearn.__version__},
        "timeframe": tf_override,
        "round_trip_fee": ROUND_TRIP_FEE,
        "corpus": [
            {
                "exchange": spec["exchange"],
                "strategy": spec["strategy"],
                "path": _rel_to_repo(spec["path"]),
                "sha256": _sha256_file(Path(spec["path"])),
            }
            for spec in db_specs
        ],
        "ohlcv_cache": {
            "path": _rel_to_repo(cache_path),
            "sha256": _sha256_file(cache_path),
            "keys": len(candles_map),
            "bars": int(sum(len(v) for v in candles_map.values())),
        },
        "jev_cache": {
            "path": _rel_to_repo(jev_cache_path),
            "sha256": _sha256_file(jev_cache_path),
            "teacher_model": jev_stats.get("teacher_model"),
            "entry_labels": jev_stats.get("jev_entry_labeled"),
            "position_labels": jev_stats.get("jev_position_labeled"),
        },
        "dataset": {
            "entry_rows": len(entry_rows),
            "position_rows": len(pos_rows),
            "entry_rows_sha256": _rows_checksum(entry_rows),
            "position_rows_sha256": _rows_checksum(pos_rows),
            "entry_label_mode": entry_label_mode,
            "tp_barrier": tp_barrier,
            "sl_barrier": sl_barrier,
        },
        "physics": {
            "path": _rel_to_repo(resolved_physics),
            "sha256": _sha256_file(resolved_physics),
            "directional_logit_bias": float(physics_bias),
        },
        "teacher_enabled": use_teacher,
    }


# The calibration corpus is restricted to the two strategies that produced the
# *actual* 1m trades.  Both databases contain many unrelated strategies and
# timeframes; using everything silently mixed 15m swing trades into the 1m
# corpus and made the thresholds meaningless.
CORPUS_DB_SPECS: list[dict[str, Any]] = [
    {
        "exchange": "binance",
        "path": REPO_ROOT / "docs" / "tradesv3binance.sqlite",
        "strategy": "Strategy312rl",
    },
    {
        "exchange": "rotich",
        "path": REPO_ROOT / "docs" / "tradesv3rotichUSDT10.sqlite",
        "strategy": "Strategy311rl",
    },
    {
        # Sprint 20.1 pipeline test: Strategy313rl backtest export (2021-01 ->
        # 2023-08, 7 Binance USDT perps, 15m), trailing-stop exits only,
        # reconstructed from the zip by scripts/reconstruct_ft_backtest.py.
        "exchange": "backtest313",
        "path": REPO_ROOT / "data" / "ledgers" / "backtest313_trailing.sqlite",
        "strategy": "Strategy313rl",
    },
    {
        # Same corpus with the fee corrected to 5 bps/side (the operator's
        # intended cost; the export ran at 50 bps). Counterfactual ledger.
        "exchange": "backtest313f5",
        "path": REPO_ROOT / "data" / "ledgers" / "backtest313_trailing_fee5.sqlite",
        "strategy": "Strategy313rl",
    },
    {
        # Fee corrected to the LIVE cost model: 5.5 bps/side
        # (config/default.yaml paper.taker_fee). Counterfactual ledger.
        "exchange": "backtest313f55",
        "path": REPO_ROOT / "data" / "ledgers" / "backtest313_trailing_fee55.sqlite",
        "strategy": "Strategy313rl",
    },
    {
        # Second Strategy313rl backtest export (2021-01 -> 2026-08, same 7
        # Binance USDT perps, 15m), recorded natively at the LIVE cost
        # 5.5 bps/side -- no fee counterfactual needed. ALL exit reasons kept:
        # the strategy brackets every trade on the opposite signal (tight
        # loss-lock stop reported as trailing_stop_loss vs a profit-gated
        # take-profit reported as long/short-signal-on), so the trailing-only
        # subset is the losing leg alone (21% WR, net -15.7k) and is not a
        # usable calibration corpus. A trailing-only ledger of the same export
        # exists at backtest313b_trailing.sqlite for the legacy convention.
        "exchange": "backtest313b",
        "path": REPO_ROOT / "data" / "ledgers" / "backtest313b_full.sqlite",
        "strategy": "Strategy313rl",
    },
    {
        # Third Strategy313rl export (2021-01 -> 2026-08, re-optimized signals,
        # 7755 trades -- 3x denser), recorded natively at the LIVE cost 5.5
        # bps/side. ALL exit reasons kept (same bracket structure: the
        # trailing_stop_loss leg is the loss-lock side, long/short-signal-on
        # the profit-gated take-profit). Its OHLCV windows use the paginated
        # fetch (MAX_WINDOW_BARS); the pre-pagination 313b caches were moved
        # aside (ohlcv_cache_strategy313rl*_archived.json) so the trade-id
        # suffix fallback cannot serve stale windows to this corpus.
        "exchange": "backtest313c",
        "path": REPO_ROOT / "data" / "ledgers" / "backtest313c_full.sqlite",
        "strategy": "Strategy313rl",
    },
    {
        # Strategy312rl backtest export backtest-result-2026-12-05_09-31-08
        # (2021-01 -> 2026-08, 7 Binance USDT perps, 15m, 14,498 trades), native
        # 5.5 bps/side. ALL exit reasons kept. Same strategy family as the live
        # `binance` corpus. Reconstructed by scripts/reconstruct_ft_backtest.py
        # (--strategy Strategy312rl --exchange backtest312 --fee 0.00055
        # --timeframe 15m) and reconciled with `s1 backtest reconcile`.
        "exchange": "backtest312",
        "path": REPO_ROOT / "data" / "ledgers" / "backtest312_full.sqlite",
        "strategy": "Strategy312rl",
    },
    {
        # Updated Binance dry-run ledger (2026-10-29 -> 2026-12-06, 678 closed
        # Strategy312rl trades), used standalone for trader_s1_15m rebuild.
        "exchange": "binance_dryrun",
        "path": REPO_ROOT / "data" / "archives" / "tradesv3binance.sqlite",
        "strategy": "Strategy312rl",
    },
]


def corpus_db_specs(
    strategy_overrides: dict[str, str] | None = None,
    exchanges: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the corpus DB specs, optionally overriding each exchange's strategy.

    ``exchanges`` restricts the corpus to one (or more) named sources so each
    strategy can be calibrated on its own instead of being pooled.
    """
    overrides = strategy_overrides or {}
    specs: list[dict[str, Any]] = []
    for spec in CORPUS_DB_SPECS:
        if exchanges is not None and spec["exchange"] not in exchanges:
            continue
        item = dict(spec)
        if item["exchange"] in overrides:
            item["strategy"] = overrides[item["exchange"]]
        specs.append(item)
    return specs


def parse_corpus_selection(value: str | None) -> set[str] | None:
    """Parse ``--corpus all|binance|rotich|binance,rotich`` into an exchange set."""
    known = {spec["exchange"] for spec in CORPUS_DB_SPECS}
    if value is None or value.strip().lower() in {"", "all"}:
        return None
    selected = {chunk.strip().lower() for chunk in value.split(",") if chunk.strip()}
    unknown = selected - known
    if unknown:
        raise ValueError(f"unknown corpus {sorted(unknown)}; choose from {sorted(known | {'all'})}")
    return selected


def corpus_cache_tag(specs: list[dict[str, Any]] | None = None) -> str:
    """Filesystem-safe tag identifying the exact corpus definition (per-exchange & strategy)."""
    selected = specs if specs is not None else CORPUS_DB_SPECS
    parts = [f"{s['exchange']}_{s['strategy']}".lower() for s in selected]
    tag = "_".join(re.sub(r"[^a-z0-9]+", "", p) for p in parts)
    return tag or "corpus"


def load_sqlite_corpus(
    specs: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    db_specs = specs if specs is not None else CORPUS_DB_SPECS
    trades: list[dict[str, Any]] = []
    pairlocks: list[dict[str, Any]] = []

    for spec in db_specs:
        default_ex = spec["exchange"]
        db_path = Path(spec["path"])
        strategy = spec["strategy"]
        if not db_path.exists():
            print(f"[warn] DB not found, skipping: {db_path.name}")
            continue
        print(f"[corpus] {db_path.name}: restricting to strategy={strategy!r}")
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row

        # Preload order execution summaries per trade_id
        order_stats: dict[int, dict[str, float]] = {}
        for r in con.execute(
            "SELECT ft_trade_id, price, average, amount, filled FROM orders WHERE ft_trade_id IS NOT NULL"
        ):
            tid = int(r["ft_trade_id"])
            req_px = float(r["price"] or 0.0)
            avg_px = float(r["average"] or req_px or 0.0)
            amt = float(r["amount"] or 0.0)
            fil = float(r["filled"] or 0.0)
            st = order_stats.setdefault(tid, {"slip_sum": 0.0, "n": 0.0, "req_amt": 0.0, "fil_amt": 0.0})
            if req_px > 0 and avg_px > 0:
                st["slip_sum"] += abs(avg_px - req_px) / req_px * 10000.0
                st["n"] += 1.0
            st["req_amt"] += max(amt, 0.0)
            st["fil_amt"] += max(fil, 0.0)

        strat_pairs: set[str] = set()
        for r in con.execute(
            "SELECT * FROM trades WHERE strategy = ? AND is_open = 0 "
            "AND close_date IS NOT NULL AND open_rate IS NOT NULL AND close_rate IS NOT NULL "
            "ORDER BY open_date",
            (strategy,),
        ):
            strat_pairs.add(r["pair"])
            tid = int(r["id"])
            ost = order_stats.get(tid, {})
            slip_bps = (ost["slip_sum"] / ost["n"]) if ost.get("n", 0) > 0 else 1.5
            fill_ratio = (
                min(1.0, ost["fil_amt"] / ost["req_amt"])
                if ost.get("req_amt", 0) > 0
                else 1.0
            )
            open_ms = _parse_ts_ms(r["open_date"])
            close_ms = _parse_ts_ms(r["close_date"])
            if close_ms <= open_ms:
                continue
            trades.append(
                {
                    "uid": f"{default_ex}_{tid}",
                    "exchange": (r["exchange"] or default_ex).lower(),
                    "pair": r["pair"],
                    "symbol": _pair_to_symbol(r["pair"]),
                    "timeframe": int(r["timeframe"] or 15),
                    "is_short": int(r["is_short"] or 0),
                    "open_rate": float(r["open_rate"]),
                    "close_rate": float(r["close_rate"]),
                    "close_profit": float(r["close_profit"] or 0.0),
                    "stake_amount": float(r["stake_amount"] or 100.0),
                    "leverage": float(r["leverage"] or 1.0),
                    "max_rate": float(r["max_rate"] or r["open_rate"]),
                    "min_rate": float(r["min_rate"] or r["open_rate"]),
                    "stop_loss_pct": abs(float(r["stop_loss_pct"] or 0.03)),
                    "strategy": r["strategy"] or "unknown",
                    "exit_reason": r["exit_reason"] or "unknown",
                    "open_ms": open_ms,
                    "close_ms": close_ms,
                    "entry_slippage_bps": float(slip_bps),
                    "partial_fill_ratio": float(fill_ratio),
                }
            )

        for r in con.execute("SELECT pair, lock_time, lock_end_time FROM pairlocks"):
            if r["pair"] not in strat_pairs:
                continue
            try:
                pairlocks.append(
                    {
                        "exchange": default_ex,
                        "pair": r["pair"],
                        "start_ms": _parse_ts_ms(r["lock_time"]),
                        "end_ms": _parse_ts_ms(r["lock_end_time"]),
                    }
                )
            except Exception:
                pass
        con.close()

    trades.sort(key=lambda x: x["open_ms"])
    return trades, pairlocks


def _fetch_klines_page(
    exchange: str,
    symbol: str,
    tf_mins: int,
    start_ms: int,
    end_ms: int,
) -> list[list[float]]:
    """One kline request (≤200 bars) with rate-limit backoff. Ascending bars."""
    interval_str = f"{tf_mins}m"
    # Kline endpoints rate-limit per IP (Binance fapi 429/418). Burst fetches
    # without backoff silently drop windows (the caller only keeps non-empty
    # results), so retry 429/418 with the server's Retry-After and exponential
    # fallback waits before giving up on a window.
    for attempt in range(4):
        try:
            with httpx.Client(timeout=12.0) as client:
                if exchange == "bybit":
                    r = client.get(
                        "https://api.bybit.com/v5/market/kline",
                        params={
                            "category": "linear",
                            "symbol": symbol,
                            "interval": str(tf_mins),
                            "start": start_ms,
                            "end": end_ms,
                            "limit": 200,
                        },
                    )
                    if r.status_code == 200:
                        lst = (r.json().get("result") or {}).get("list") or []
                        # Bybit returns newest-first: [startTime, open, high, low, close, volume, turnover]
                        rows = [
                            [float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
                            for x in reversed(lst)
                        ]
                        if rows:
                            return rows
                # Binance futures (also fallback if symbol missing on bybit)
                r = client.get(
                    "https://fapi.binance.com/fapi/v1/klines",
                    params={
                        "symbol": symbol,
                        "interval": interval_str,
                        "startTime": start_ms,
                        "endTime": end_ms,
                        "limit": 200,
                    },
                )
                if r.status_code == 200:
                    return [
                        [float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])]
                        for x in r.json()
                    ]
                if r.status_code in (418, 429):
                    try:
                        retry_after = float(r.headers.get("Retry-After") or 0.0)
                    except (TypeError, ValueError):
                        retry_after = 0.0
                    time.sleep(max(retry_after, min(60.0, 5.0 * (2 ** attempt))))
                    continue
                if 400 <= r.status_code < 500:
                    break  # permanent client error (e.g. unknown symbol)
                time.sleep(2.0 * (attempt + 1))
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return []


# Post-entry horizon bound for candle windows, paginated in 200-bar pages.
# The previous hard cap (140 post-entry bars) silently truncated long-held
# trades: 94-96% of the 1m dry-run trades (median hold ~23h) and 57% of the
# 15m backtest corpus exceeded it, leaving the position head ZERO training
# states beyond ~2.3h at 1m. 2000 bars ≈ 33h at 1m / 20 days at 15m; raise
# if live holds exceed that (each +2000 bars ≈ 10 extra requests per trade).
MAX_WINDOW_BARS = 2000


def _fetch_klines_one(
    exchange: str,
    symbol: str,
    tf_mins: int,
    start_ms: int,
    end_ms: int,
) -> list[list[float]]:
    """All candles in [start_ms, end_ms], paginating 200-bar requests."""
    bars: list[list[float]] = []
    cursor = start_ms
    while cursor < end_ms and len(bars) < MAX_WINDOW_BARS:
        page = _fetch_klines_page(exchange, symbol, tf_mins, cursor, end_ms)
        if not page:
            break
        bars.extend(page)
        if len(page) < 200:
            break  # range exhausted (server returned fewer than the limit)
        next_cursor = int(page[-1][0]) + 1
        if next_cursor <= cursor:
            break  # defensive: non-advancing cursor
        cursor = next_cursor
    return bars[:MAX_WINDOW_BARS]


def _window_covers_trade(window: list[list[float]], open_ms: int) -> bool:
    """Verify a cached candle window actually covers this trade's entry timestamp."""
    if not window or len(window) < 10:
        return False
    return float(window[0][0]) <= float(open_ms) <= float(window[-1][0])


def fetch_or_load_candles(
    trades: list[dict[str, Any]],
    cache_path: Path,
    tf_override: int | None = None,
) -> dict[str, list[list[float]]]:
    resolved: dict[str, list[list[float]]] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        # Resolve corpus uids against the cache. Uids embed the corpus label
        # ("backtest313_12"); the same underlying trades may be relabelled
        # ("backtest313f5_12"), so fall back to matching the trade-id suffix
        # ONLY when the cached window actually covers the trade's open_ms.
        suffix_index: dict[str, str] = {}
        for key, window in cached.items():
            _, _, tail = key.partition("_")
            suffix_index.setdefault(tail, key)
        for tr in trades:
            uid = tr["uid"]
            if uid in cached and _window_covers_trade(cached[uid], tr["open_ms"]):
                resolved[uid] = cached[uid]
                continue
            _, _, tail = uid.partition("_")
            alt = suffix_index.get(tail)
            if alt is not None and _window_covers_trade(cached[alt], tr["open_ms"]):
                resolved[uid] = cached[alt]
        if len(resolved) >= int(0.8 * len(trades)):
            print(
                f"[cache] Loaded OHLCV windows for {len(resolved)}/{len(trades)} "
                f"trades from {cache_path.name}"
            )
            return resolved

    print(f"[ohlcv] Fetching historical {tf_override or 'native'}m candle windows for {len(trades)} trades...")
    # Seed with windows already resolved from the cache and fetch only the
    # missing ones, then write the MERGED dict back. Overwriting the file with
    # only this run's successes destroyed prior partial progress (a later run
    # that tripped rate limits re-wiped a 63%-complete cache to {}).
    out: dict[str, list[list[float]]] = dict(resolved)
    todo = [tr for tr in trades if tr["uid"] not in out]
    if not todo:
        return out

    def _job(tr: dict[str, Any]) -> tuple[str, list[list[float]]]:
        tf = tf_override if tf_override is not None else tr["timeframe"]
        bar_ms = tf * 60_000
        start_ms = tr["open_ms"] - 45 * bar_ms
        # Full post-entry horizon, paginated (see MAX_WINDOW_BARS): the old
        # 140-bar single-request cap left position-checkpoint states blind
        # beyond ~2.3h at 1m / 35h at 15m on long-held trades.
        end_ms = tr["close_ms"] + 6 * bar_ms
        kl = _fetch_klines_one(tr["exchange"], tr["symbol"], tf, start_ms, end_ms)
        return tr["uid"], kl

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_job, tr) for tr in todo]
        for f in as_completed(futs):
            uid, kl = f.result()
            if len(kl) >= 10:
                out[uid] = kl

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out))
    print(f"[ohlcv] Cached {len(out)}/{len(trades)} trade OHLCV windows -> {cache_path.name}")
    return out


def _rolling_context(
    closed_before: list[dict[str, Any]],
    pair: str,
    ts_ms: int,
    tf_mins: int,
    pairlocks: list[dict[str, Any]],
) -> dict[str, float]:
    active_locks = sum(1 for pl in pairlocks if pl["start_ms"] <= ts_ms <= pl["end_ms"])
    if not closed_before:
        return {
            "timeframe_mins": float(tf_mins),
            "prior_global_win_rate": 0.45,
            "prior_pair_win_rate": 0.45,
            "prior_long_win_rate": 0.45,
            "prior_short_win_rate": 0.45,
            "prior_avg_profit": 0.0,
            "prior_profit_factor": 1.0,
            "prior_recent_drawdown": 0.0,
            "prior_consecutive_losses": 0.0,
            "prior_trade_freq_24h": 0.0,
            "prior_avg_slippage_bps": 2.0,
            "active_pairlocks": float(active_locks),
        }

    recent = closed_before[-120:]
    profits = [t["close_profit"] for t in recent]
    wins = sum(1 for p in profits if p > 0)
    g_wr = wins / len(profits)

    pair_tr = [t for t in closed_before if t["pair"] == pair][-30:]
    p_wr = (sum(1 for t in pair_tr if t["close_profit"] > 0) / len(pair_tr)) if len(pair_tr) >= 3 else g_wr

    long_tr = [t for t in recent if t["is_short"] == 0]
    short_tr = [t for t in recent if t["is_short"] == 1]
    l_wr = (sum(1 for t in long_tr if t["close_profit"] > 0) / len(long_tr)) if len(long_tr) >= 3 else g_wr
    s_wr = (sum(1 for t in short_tr if t["close_profit"] > 0) / len(short_tr)) if len(short_tr) >= 3 else g_wr

    pos_sum = sum(p for p in profits if p > 0)
    neg_sum = abs(sum(p for p in profits if p < 0))
    pf = float(np.clip(pos_sum / max(neg_sum, 1e-4), 0.2, 4.0))

    # Recent drawdown over last 30 closed trades
    cum = 0.0
    peak = 0.0
    dd = 0.0
    for p in profits[-30:]:
        cum += p
        peak = max(peak, cum)
        dd = max(dd, peak - cum)

    consec_loss = 0
    for p in reversed(profits):
        if p <= 0:
            consec_loss += 1
        else:
            break

    day_ago = ts_ms - 86_400_000
    freq_24h = sum(1 for t in recent if t["close_ms"] >= day_ago)
    avg_slip = float(np.mean([t["entry_slippage_bps"] for t in recent[-30:]]))

    return {
        "timeframe_mins": float(tf_mins),
        "prior_global_win_rate": float(g_wr),
        "prior_pair_win_rate": float(p_wr),
        "prior_long_win_rate": float(l_wr),
        "prior_short_win_rate": float(s_wr),
        "prior_avg_profit": float(np.mean(profits)),
        "prior_profit_factor": pf,
        "prior_recent_drawdown": float(dd),
        "prior_consecutive_losses": float(min(consec_loss, 12)),
        "prior_trade_freq_24h": float(freq_24h),
        "prior_avg_slippage_bps": float(avg_slip),
        "active_pairlocks": float(active_locks),
    }


def entry_label(
    *,
    is_short: bool,
    net_ret: float,
    mfe: float,
    mae: float,
    mode: str = "net",
    tp_barrier: float = 0.02,
    sl_barrier: float = 0.02,
) -> dict[str, Any]:
    """Empirical entry-label for one closed trade.

    Class layout (ENTRY_CLASSES): 0 = GO_LONG, 1 = GO_SHORT, 2 = DO_NOTHING.

    - ``mode="net"`` (legacy, default): label from the final fee-adjusted
      outcome (``net_ret``). Couples entry quality to the exit policy that
      closed the trade.
    - ``mode="mfe"`` (path-based, Sprint 20.1): the entry was RIGHT when the
      trade's favorable excursion reached ``tp_barrier`` — independent of the
      exit policy. When the adverse excursion is at least as large, the
      favorable excursion is considered dominated (ledger extremes carry no
      ordering, so both-barriers-touched is resolved conservatively).

    ``mfe``/``mae`` are signed-neutral excursion ratios (favorable/adverse),
    strictly non-negative.
    """
    if mode == "mfe":
        if mfe >= tp_barrier and mfe >= mae:
            if is_short:
                return {"emp_probs": [0.03, 0.82, 0.15], "hard_y": 1, "dir_profitable": 1}
            return {"emp_probs": [0.82, 0.03, 0.15], "hard_y": 0, "dir_profitable": 1}
        if mae >= sl_barrier:
            opp_mass = 0.18 if mae >= 2 * sl_barrier else 0.05
            if is_short:
                return {
                    "emp_probs": [opp_mass, 0.05, 0.95 - opp_mass],
                    "hard_y": 2,
                    "dir_profitable": 0,
                }
            return {
                "emp_probs": [0.05, opp_mass, 0.95 - opp_mass],
                "hard_y": 2,
                "dir_profitable": 0,
            }
        return {"emp_probs": [0.10, 0.10, 0.80], "hard_y": 2, "dir_profitable": 0}

    # Legacy net mode: final outcome only (exact pre-Sprint-20.1 behavior).
    if net_ret > 0.0025 and not is_short:
        return {"emp_probs": [0.82, 0.03, 0.15], "hard_y": 0, "dir_profitable": 1}
    if net_ret > 0.0025 and is_short:
        return {"emp_probs": [0.03, 0.82, 0.15], "hard_y": 1, "dir_profitable": 1}
    if net_ret < -0.0040:
        opp_mass = 0.18 if net_ret < -0.020 else 0.05
        if is_short:
            return {"emp_probs": [opp_mass, 0.05, 0.95 - opp_mass], "hard_y": 2, "dir_profitable": 0}
        return {"emp_probs": [0.05, opp_mass, 0.95 - opp_mass], "hard_y": 2, "dir_profitable": 0}
    return {"emp_probs": [0.10, 0.10, 0.80], "hard_y": 2, "dir_profitable": 0}


def build_datasets(
    trades: list[dict[str, Any]],
    pairlocks: list[dict[str, Any]],
    candles_map: dict[str, list[list[float]]],
    tf_override: int | None = None,
    entry_label_mode: str = "net",
    tp_barrier: float = 0.02,
    sl_barrier: float = 0.02,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entry_rows: list[dict[str, Any]] = []
    pos_rows: list[dict[str, Any]] = []

    for idx, tr in enumerate(trades):
        kl = candles_map.get(tr["uid"])
        if not kl:
            continue

        tf = tf_override if tf_override is not None else tr["timeframe"]
        bar_ms = tf * 60_000
        # Strictly CLOSED candles BEFORE open_ms (zero forming-bar lookahead!)
        pre_kl = [c for c in kl if c[0] + bar_ms <= tr["open_ms"]]
        if len(pre_kl) < 8:
            continue

        # Strictly closed trades BEFORE tr["open_ms"]
        closed_before = [t for t in trades[:idx] if t["close_ms"] < tr["open_ms"]]
        ctx = _rolling_context(closed_before, tr["pair"], tr["open_ms"], tf, pairlocks)
        vec, feat_dict = build_entry_vector(pre_kl, ctx)

        open_px = tr["open_rate"]
        net_ret = tr["close_profit"]
        mae = (
            max(0.0, (tr["max_rate"] - open_px) / max(open_px, 1e-9))
            if tr["is_short"]
            else max(0.0, (open_px - tr["min_rate"]) / max(open_px, 1e-9))
        )
        # Favorable excursion (path-based label input; also whole-hold extreme,
        # which is why it is a LABEL only and never a feature).
        mfe = (
            max(0.0, (open_px - tr["min_rate"]) / max(open_px, 1e-9))
            if tr["is_short"]
            else max(0.0, (tr["max_rate"] - open_px) / max(open_px, 1e-9))
        )

        # Empirical entry target. Legacy 'net': final outcome. 'mfe': path
        # barrier label — entry quality decoupled from the exit policy.
        lab = entry_label(
            is_short=bool(tr["is_short"]),
            net_ret=net_ret,
            mfe=mfe,
            mae=mae,
            mode=entry_label_mode,
            tp_barrier=tp_barrier,
            sl_barrier=sl_barrier,
        )
        emp_probs = lab["emp_probs"]
        hard_y = lab["hard_y"]
        dir_profitable = lab["dir_profitable"]
        if entry_label_mode == "mfe":
            # Regression target = path edge: favorable minus adverse excursion,
            # direction-agnostic (direction is carried by the class labels).
            asset_ret = mfe - mae
        else:
            asset_ret = net_ret * (-1.0 if tr["is_short"] else 1.0)

        entry_rows.append(
            {
                "id": tr["uid"],
                "kind": "real_trade",
                "timestamp_ms": tr["open_ms"],
                "pair": tr["pair"],
                "timeframe": f"{tr['timeframe']}m",
                "x": vec.tolist(),
                "feat_summary": {
                    "pair": tr["pair"],
                    "timeframe": f"{tr['timeframe']}m",
                    "ret_1": round(feat_dict["ret_1"], 5),
                    "ret_6": round(feat_dict["ret_6"], 5),
                    "ema_trend_spread": round(feat_dict["ema_trend_spread"], 5),
                    "rsi_14_norm": round(feat_dict["rsi_14"], 3),
                    "atr_pct_14": round(feat_dict["atr_pct_14"], 5),
                    "vol_zscore_20": round(feat_dict["vol_zscore_20"], 3),
                    "prior_pair_win_rate": round(feat_dict["prior_pair_win_rate"], 3),
                    "prior_consecutive_losses": int(feat_dict["prior_consecutive_losses"]),
                    "active_pairlocks": int(feat_dict["active_pairlocks"]),
                },
                "emp_probs": emp_probs,
                "hard_y": hard_y,
                "signed_asset_ret": float(asset_ret),
                "realized_ret": float(net_ret),
                "realized_risk": float(max(mae, 0.002)),
                "profitable": dir_profitable,
                "trade_side": -1.0 if tr["is_short"] else 1.0,
            }
        )

        # Sample quiet pre-entry background bar (20 bars earlier) if flat/choppy -> DO_NOTHING sample
        if len(pre_kl) >= 28 and idx % 2 == 0:
            bg_slice = pre_kl[:-12]
            fwd_c = pre_kl[-6][4]
            cur_c = bg_slice[-1][4]
            fwd_ret = (fwd_c - cur_c) / max(cur_c, 1e-9)
            if abs(fwd_ret) < 0.0030:
                bg_ts = int(bg_slice[-1][0])
                bg_vec, bg_feats = build_entry_vector(bg_slice, ctx)
                entry_rows.append(
                    {
                        "id": f"{tr['uid']}_flat",
                        "kind": "flat_bar",
                        "timestamp_ms": bg_ts,
                        "pair": tr["pair"],
                        "timeframe": f"{tr['timeframe']}m",
                        "x": bg_vec.tolist(),
                        "feat_summary": {
                            "pair": tr["pair"],
                            "timeframe": f"{tr['timeframe']}m",
                            "ret_1": round(bg_feats["ret_1"], 5),
                            "ret_6": round(bg_feats["ret_6"], 5),
                            "ema_trend_spread": round(bg_feats["ema_trend_spread"], 5),
                            "rsi_14_norm": round(bg_feats["rsi_14"], 3),
                            "atr_pct_14": round(bg_feats["atr_pct_14"], 5),
                            "vol_zscore_20": round(bg_feats["vol_zscore_20"], 3),
                            "prior_pair_win_rate": round(bg_feats["prior_pair_win_rate"], 3),
                            "prior_consecutive_losses": int(bg_feats["prior_consecutive_losses"]),
                            "active_pairlocks": int(bg_feats["active_pairlocks"]),
                        },
                        "emp_probs": [0.08, 0.08, 0.84],
                        "hard_y": 2,
                        "signed_asset_ret": float(fwd_ret),
                        "realized_ret": float(abs(fwd_ret) - ROUND_TRIP_FEE),
                        "realized_risk": float(max(bg_feats["atr_pct_14"], 0.003)),
                        "profitable": 0,
                        "trade_side": 0.0,
                    }
                )

        # Position-management checkpoints inside the open trade (strictly closed bars!)
        during_kl = [c for c in kl if tr["open_ms"] < c[0] + bar_ms <= tr["close_ms"]]
        if len(during_kl) >= 3:
            # Early checkpoints matter: the deployed artifact only sampled 35% /
            # 70% of the hold, so at 15m bars it never saw the 1-4 bar horizon
            # where the live loop actually makes exit decisions. Include the
            # first three closed bars (bounded by the trade) plus the legacy
            # fractions so the Position Head is in-distribution early on.
            n_during = len(during_kl)
            cp_indices = sorted(
                {
                    0,
                    1,
                    min(2, n_during - 1),
                    min(n_during - 1, max(0, int(n_during * 0.35))),
                    min(n_during - 1, max(0, int(n_during * 0.70))),
                }
            )
            for cp_idx in cp_indices:
                cp_bar = during_kl[cp_idx]
                cp_close_ts = int(cp_bar[0] + bar_ms)
                upto_kl = [c for c in kl if c[0] + bar_ms <= cp_close_ts]
                seen_during = during_kl[: cp_idx + 1]
                cur_px = cp_bar[4]
                hi_so_far = max(c[2] for c in seen_during)
                lo_so_far = min(c[3] for c in seen_during)

                if tr["is_short"] == 0:
                    upnl = (cur_px - open_px) / max(open_px, 1e-9) - 0.001
                    mfe_sf = max(0.0, (hi_so_far - open_px) / max(open_px, 1e-9))
                    mae_sf = max(0.0, (open_px - lo_so_far) / max(open_px, 1e-9))
                else:
                    upnl = (open_px - cur_px) / max(open_px, 1e-9) - 0.001
                    mfe_sf = max(0.0, (open_px - lo_so_far) / max(open_px, 1e-9))
                    mae_sf = max(0.0, (hi_so_far - open_px) / max(open_px, 1e-9))

                giveback = max(0.0, mfe_sf - max(upnl, 0.0))
                elapsed_m = max(1.0, (cp_close_ts - tr["open_ms"]) / 60_000.0)
                dist_stop = max(0.001, tr["stop_loss_pct"] + upnl)

                pos_state = {
                    "is_short": float(tr["is_short"]),
                    "unrealized_pnl_pct": float(upnl),
                    "mfe_pct": float(mfe_sf),
                    "mae_pct": float(mae_sf),
                    "mfe_giveback_pct": float(giveback),
                    "elapsed_minutes": float(elapsed_m),
                    "elapsed_bars": float(cp_idx + 1),
                    "dist_to_stop_pct": float(dist_stop),
                    "leverage": float(tr["leverage"]),
                    "entry_slippage_bps": float(tr["entry_slippage_bps"]),
                    "partial_fill_ratio": float(tr["partial_fill_ratio"]),
                }
                p_vec, p_feats = build_position_vector(upto_kl, pos_state, ctx)
                rem_ret = float(net_ret - upnl)

                # Optimal position action from realized remaining trajectory:
                # 0=HOLD, 1=EXIT, 2=REDUCE_POSITION, 3=INCREASE_POSITION
                if rem_ret <= -0.0050:
                    p_emp = [0.08, 0.76, 0.14, 0.02]
                    p_hard = 1  # EXIT
                elif upnl >= 0.012 and rem_ret < 0.0015:
                    p_emp = [0.18, 0.22, 0.55, 0.05]
                    p_hard = 2  # REDUCE_POSITION (lock profit near top)
                elif upnl >= 0.004 and rem_ret >= 0.012 and mae_sf < 0.010:
                    p_emp = [0.28, 0.04, 0.08, 0.60]
                    p_hard = 3  # INCREASE_POSITION (strong runner)
                else:
                    p_emp = [0.74, 0.10, 0.10, 0.06]
                    p_hard = 0  # HOLD

                pos_rows.append(
                    {
                        "id": f"{tr['uid']}_cp_{cp_idx}",
                        "timestamp_ms": cp_close_ts,
                        "pair": tr["pair"],
                        "x": p_vec.tolist(),
                        "feat_summary": {
                            "pair": tr["pair"],
                            "direction": "SHORT" if tr["is_short"] else "LONG",
                            "unrealized_pnl_pct": round(upnl, 4),
                            "mfe_pct": round(mfe_sf, 4),
                            "mae_pct": round(mae_sf, 4),
                            "mfe_giveback_pct": round(giveback, 4),
                            "elapsed_minutes": round(elapsed_m, 1),
                            "dist_to_stop_pct": round(dist_stop, 4),
                            "ret_3": round(p_feats["ret_3"], 5),
                            "atr_pct_14": round(p_feats["atr_pct_14"], 5),
                        },
                        "emp_probs": p_emp,
                        "hard_y": p_hard,
                        "rem_ret": rem_ret,
                    }
                )

    entry_rows.sort(key=lambda r: r["timestamp_ms"])
    pos_rows.sort(key=lambda r: r["timestamp_ms"])
    return entry_rows, pos_rows


def distill_with_jev(
    entry_rows: list[dict[str, Any]],
    pos_rows: list[dict[str, Any]],
    cache_path: Path,
    max_entry_queries: int = 180,
    max_pos_queries: int = 120,
    use_teacher: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Query live TypeSafe Jev on stratified states, cache responses, and propagate
    Jev's soft distributions across the full dataset blended with empirical targets.

    ``use_teacher=False`` skips every live query and blends on empirical
    outcomes only (zero API cost).
    """
    cache: dict[str, Any] = {"entry": {}, "pos": {}, "teacher_model": "offline"}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
    client = JevTeacherClient()
    if use_teacher and client.is_available():
        # Stratified indices across time
        e_step = max(1, len(entry_rows) // max_entry_queries)
        e_targets = [r for r in entry_rows[::e_step][:max_entry_queries] if r["id"] not in cache["entry"]]

        p_step = max(1, len(pos_rows) // max_pos_queries)
        p_targets = [r for r in pos_rows[::p_step][:max_pos_queries] if r["id"] not in cache["pos"]]

        if e_targets or p_targets:
            print(
                f"[jev] Distilling {len(e_targets)} entry + {len(p_targets)} position states via live TypeSafe Jev..."
            )
            with ThreadPoolExecutor(max_workers=12) as pool:
                e_futs = {pool.submit(client.label_entry_state, r["feat_summary"]): r["id"] for r in e_targets}
                for f in as_completed(e_futs):
                    rid = e_futs[f]
                    res = f.result()
                    if res:
                        cache["entry"][rid] = res
                        cache["teacher_model"] = res.get("teacher_model", "jev-latest")

                p_futs = {pool.submit(client.label_position_state, r["feat_summary"]): r["id"] for r in p_targets}
                for f in as_completed(p_futs):
                    rid = p_futs[f]
                    res = f.result()
                    if res:
                        cache["pos"][rid] = res

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2))
            print(
                f"[jev] Cached {len(cache['entry'])} entry & {len(cache['pos'])} position Jev judgments ({cache['teacher_model']})"
            )

    # Propagate Jev soft probabilities across unlabeled rows via surrogate regressor,
    # then blend 45% Jev soft target + 55% realized empirical outcome target.
    X_e = np.array([r["x"] for r in entry_rows], dtype=np.float64)
    emp_e = np.array([r["emp_probs"] for r in entry_rows], dtype=np.float64)

    labeled_e_idx = [i for i, r in enumerate(entry_rows) if r["id"] in cache["entry"]]
    if len(labeled_e_idx) >= 20:
        Xe_lab = X_e[labeled_e_idx]
        Ye_lab = np.array(
            [
                [
                    cache["entry"][entry_rows[i]["id"]]["probs"]["GO_LONG"],
                    cache["entry"][entry_rows[i]["id"]]["probs"]["GO_SHORT"],
                    cache["entry"][entry_rows[i]["id"]]["probs"]["DO_NOTHING"],
                ]
                for i in labeled_e_idx
            ],
            dtype=np.float64,
        )
        sur_e = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=80, max_depth=3, random_state=42))
        sur_e.fit(Xe_lab, Ye_lab)
        jev_e = np.clip(sur_e.predict(X_e), 0.01, 0.99)
        for i in labeled_e_idx:
            jev_e[i] = [
                cache["entry"][entry_rows[i]["id"]]["probs"]["GO_LONG"],
                cache["entry"][entry_rows[i]["id"]]["probs"]["GO_SHORT"],
                cache["entry"][entry_rows[i]["id"]]["probs"]["DO_NOTHING"],
            ]
        jev_e /= np.sum(jev_e, axis=1, keepdims=True)
        blended_e = 0.45 * jev_e + 0.55 * emp_e
    else:
        blended_e = emp_e
    blended_e /= np.sum(blended_e, axis=1, keepdims=True)

    X_p = np.array([r["x"] for r in pos_rows], dtype=np.float64)
    emp_p = np.array([r["emp_probs"] for r in pos_rows], dtype=np.float64)
    labeled_p_idx = [i for i, r in enumerate(pos_rows) if r["id"] in cache["pos"]]
    if len(labeled_p_idx) >= 20:
        Xp_lab = X_p[labeled_p_idx]
        Yp_lab = np.array(
            [
                [cache["pos"][pos_rows[i]["id"]]["probs"][k] for k in POSITION_CLASSES]
                for i in labeled_p_idx
            ],
            dtype=np.float64,
        )
        sur_p = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=80, max_depth=3, random_state=42))
        sur_p.fit(Xp_lab, Yp_lab)
        jev_p = np.clip(sur_p.predict(X_p), 0.01, 0.99)
        for i in labeled_p_idx:
            jev_p[i] = [cache["pos"][pos_rows[i]["id"]]["probs"][k] for k in POSITION_CLASSES]
        jev_p /= np.sum(jev_p, axis=1, keepdims=True)
        blended_p = 0.45 * jev_p + 0.55 * emp_p
    else:
        blended_p = emp_p
    blended_p /= np.sum(blended_p, axis=1, keepdims=True)

    stats = {
        "teacher_model": cache.get("teacher_model", "jev-latest"),
        "jev_entry_labeled": len(labeled_e_idx),
        "jev_position_labeled": len(labeled_p_idx),
    }
    return blended_e, blended_p, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & calibrate trader-s1.")
    ap.add_argument("--timeframe", choices=["auto", "1", "15"], default="auto")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument(
        "--corpus",
        default="all",
        help="Corpus source(s) to calibrate on: 'all' (default), 'binance', 'rotich', or a comma list.",
    )
    ap.add_argument(
        "--strategies",
        default=None,
        help=(
            "Comma-separated exchange=strategy overrides for the calibration corpus, "
            "e.g. 'binance=Strategy312rl,rotich=Strategy311rl'. Defaults to the "
            "faithful 1m strategies (Strategy312rl + Strategy311rl)."
        ),
    )
    ap.add_argument(
        "--no-teacher",
        action="store_true",
        help="Skip live Jev distillation (zero API cost; empirical targets only).",
    )
    ap.add_argument(
        "--entry-label",
        choices=["net", "mfe"],
        default="net",
        help=(
            "Entry-head label source: 'net' = final outcome (legacy); 'mfe' = "
            "path barrier label (entry reached tp_barrier favorably, decoupled "
            "from the exit policy)."
        ),
    )
    ap.add_argument(
        "--tp-barrier",
        type=float,
        default=0.02,
        help="MFE-mode favorable barrier (fraction; default 0.02).",
    )
    ap.add_argument(
        "--sl-barrier",
        type=float,
        default=0.02,
        help="MFE-mode adverse barrier (fraction; default 0.02).",
    )
    args = ap.parse_args()

    overrides: dict[str, str] = {}
    if args.strategies:
        for chunk in args.strategies.split(","):
            if not chunk.strip():
                continue
            key, _, value = chunk.partition("=")
            overrides[key.strip()] = value.strip()
    db_specs = corpus_db_specs(overrides, parse_corpus_selection(args.corpus))
    cache_tag = corpus_cache_tag(db_specs)

    tf_override = None if args.timeframe == "auto" else int(args.timeframe)
    cache_suffix = f"{cache_tag}_{tf_override}m" if tf_override else cache_tag
    corpus_name = "_".join(sorted(spec["exchange"] for spec in db_specs))
    default_name = f"trader_s1_{tf_override}m" if tf_override else "trader_s1_v1"
    if args.output_dir is None and corpus_name and corpus_name != "binance_rotich":
        default_name = f"{default_name}_{corpus_name}"
    out_path = (
        Path(args.output_dir)
        if args.output_dir
        else REPO_ROOT / "models" / default_name
    )

    t_start = time.perf_counter()
    _load_env()
    trades, pairlocks = load_sqlite_corpus(db_specs)
    tf_counts: dict[int, int] = {}
    for tr in trades:
        tf_counts[tr["timeframe"]] = tf_counts.get(tr["timeframe"], 0) + 1
    print(
        f"[corpus] Loaded {len(trades)} closed futures trades & {len(pairlocks)} pairlocks "
        f"(tf={args.timeframe}, timeframes={tf_counts})"
    )

    ohlcv_cache_path = REPO_ROOT / "data" / f"ohlcv_cache_{cache_suffix}.json"
    candles_map = fetch_or_load_candles(
        trades,
        ohlcv_cache_path,
        tf_override=tf_override,
    )
    entry_rows, pos_rows = build_datasets(
        trades,
        pairlocks,
        candles_map,
        tf_override=tf_override,
        entry_label_mode=args.entry_label,
        tp_barrier=args.tp_barrier,
        sl_barrier=args.sl_barrier,
    )
    print(f"[dataset] Built {len(entry_rows)} point-in-time Entry rows & {len(pos_rows)} Position rows")

    jev_cache_path = REPO_ROOT / "data" / "distill" / f"jev_cache_{cache_suffix}.json"
    soft_e, soft_p, jev_stats = distill_with_jev(
        entry_rows,
        pos_rows,
        jev_cache_path,
        use_teacher=not args.no_teacher,
    )

    # Strict chronological 70 / 15 / 15 split
    n_e = len(entry_rows)
    e_tr_end = int(0.70 * n_e)
    e_va_end = int(0.85 * n_e)

    X_e = np.array([r["x"] for r in entry_rows], dtype=np.float64)
    y_e = np.array([r["hard_y"] for r in entry_rows], dtype=np.int64)
    asset_ret_e = np.array([r["signed_asset_ret"] for r in entry_rows], dtype=np.float64)
    risk_e = np.array([r["realized_risk"] for r in entry_rows], dtype=np.float64)
    prof_e = np.array([r["profitable"] for r in entry_rows], dtype=np.int64)

    n_p = len(pos_rows)
    p_tr_end = int(0.70 * n_p)
    p_va_end = int(0.85 * n_p)

    X_p = np.array([r["x"] for r in pos_rows], dtype=np.float64)
    y_p = np.array([r["hard_y"] for r in pos_rows], dtype=np.int64)
    rem_p = np.array([r["rem_ret"] for r in pos_rows], dtype=np.float64)

    model = SystemOneTraderModel()
    e_cal = model.fit_entry(
        X_e[:e_tr_end],
        soft_e[:e_tr_end],
        y_e[:e_tr_end],
        asset_ret_e[:e_tr_end],
        risk_e[:e_tr_end],
        prof_e[:e_tr_end],
        X_e[e_tr_end:e_va_end],
        y_e[e_tr_end:e_va_end],
        asset_ret_e[e_tr_end:e_va_end],
        prof_e[e_tr_end:e_va_end],
        trade_side_val=np.ones(e_va_end - e_tr_end, dtype=np.float64),
    )
    p_cal = model.fit_position(
        X_p[:p_tr_end],
        soft_p[:p_tr_end],
        y_p[:p_tr_end],
        rem_p[:p_tr_end],
        X_p[p_tr_end:p_va_end],
        y_p[p_tr_end:p_va_end],
    )

    # Evaluate on UNSEEN chronological holdout test split (final 15%)
    X_e_te = X_e[e_va_end:]
    y_e_te = y_e[e_va_end:]
    te_entry_rows = entry_rows[e_va_end:]

    te_e_logits = model._entry_raw_logits(X_e_te)
    cfg = model._get_physics_config()
    if cfg.entry_directional_logit_bias != 0.0:
        half_bias = 0.5 * float(cfg.entry_directional_logit_bias)
        te_e_logits = te_e_logits.copy()
        te_e_logits[:, 0] += half_bias
        te_e_logits[:, 1] -= half_bias
    te_e_probs = _softmax(te_e_logits, model.entry_temp)
    te_e_ece = expected_calibration_error(te_e_probs, y_e_te)
    te_e_acc = float(np.mean(np.argmax(te_e_probs, axis=1) == y_e_te))

    X_p_te = X_p[p_va_end:]
    y_p_te = y_p[p_va_end:]
    te_p_logits = model._pos_raw_logits(X_p_te)
    te_p_probs = _softmax(te_p_logits, model.pos_temp)
    te_p_ece = expected_calibration_error(te_p_probs, y_p_te)
    te_p_acc = float(np.mean(np.argmax(te_p_probs, axis=1) == y_p_te))

    # Out-of-sample trading simulation on unseen real trades in holdout.
    # This mirrors the LIVE entry policy:
    #   * the dominant directional side is evaluated (never skipped because the
    #     no-trade class happens to be the argmax), and
    #   * the round-trip execution cost is the real paper/live cost from
    #     config/default.yaml: 2 * 5.5 bps taker + 2 * 2 bps slippage = 15 bps.
    real_te = [(i, r) for i, r in enumerate(te_entry_rows) if r["kind"] == "real_trade"]
    raw_rets = [r["realized_ret"] for _, r in real_te]
    s1_rets: list[float] = []
    s1_realized_rets: list[float] = []
    s1_long = 0
    s1_short = 0
    for local_i, r in real_te:
        probs = te_e_probs[local_i]
        dir_idx = 0 if float(probs[0]) >= float(probs[1]) else 1
        conf = float(probs[dir_idx])
        p_prof = float(model.entry_prof_iso.predict([1.0 - probs[2]])[0])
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
            signed_move = float(model.entry_ret_reg.predict(X_e_te[local_i].reshape(1, -1))[0])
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
            s1_long += int(dir_idx == 0)
            s1_short += int(dir_idx == 1)
            # Net realized return of System 1's chosen direction after the
            # actual 15 bps round-trip execution cost.
            net_s1 = pred_dir * r["signed_asset_ret"] - ROUND_TRIP_FEE
            s1_rets.append(float(net_s1))
            # Path-independent accounting: the SAME gate scored on the trade's
            # realized net outcome under the corpus's own exit policy. In mfe
            # label mode signed_asset_ret is the path edge (label-consistent,
            # circular by construction) — this is the non-circular companion.
            s1_realized_rets.append(float(pred_dir * r["realized_ret"] - ROUND_TRIP_FEE))

    def _pf(vals: list[float]) -> float:
        gp = sum(v for v in vals if v > 0)
        gl = abs(sum(v for v in vals if v < 0))
        return round(gp / max(gl, 1e-6), 3)

    holdout_report = {
        **jev_stats,
        **e_cal,
        **p_cal,
        "entry_rows_total": n_e,
        "position_rows_total": n_p,
        "holdout_entry_acc": round(te_e_acc, 4),
        "holdout_entry_ece": round(te_e_ece, 4),
        "holdout_position_acc": round(te_p_acc, 4),
        "holdout_position_ece": round(te_p_ece, 4),
        "holdout_raw_trades": len(raw_rets),
        "holdout_raw_win_rate": round(sum(1 for x in raw_rets if x > 0) / max(len(raw_rets), 1), 4),
        "holdout_raw_cum_return_pct": round(sum(raw_rets) * 100.0, 2),
        "holdout_raw_profit_factor": _pf(raw_rets),
        "holdout_s1_trades_taken": len(s1_rets),
        "holdout_s1_long_trades": s1_long,
        "holdout_s1_short_trades": s1_short,
        "holdout_s1_win_rate": round(sum(1 for x in s1_rets if x > 0) / max(len(s1_rets), 1), 4),
        "holdout_s1_cum_return_pct": round(sum(s1_rets) * 100.0, 2),
        "holdout_s1_profit_factor": _pf(s1_rets),
        # Non-circular companion: the same gates scored on the trades'
        # realized net outcome (final, under the corpus's own exit policy).
        # In label mode "net" this equals the metrics above; in "mfe" mode it
        # is the honest number.
        "s1_realized_rets": s1_realized_rets,
        "holdout_s1_realized_win_rate": round(
            sum(1 for x in s1_realized_rets if x > 0) / max(len(s1_realized_rets), 1), 4
        ),
        "holdout_s1_realized_cum_return_pct": round(sum(s1_realized_rets) * 100.0, 2),
        "holdout_s1_realized_profit_factor": _pf(s1_realized_rets),
        "holdout_policy": "dominant_directional_side",
        "holdout_round_trip_cost": ROUND_TRIP_FEE,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        # Manifest provenance: exact training inputs (ledger/cache/label
        # checksums, dataset digests, code state) so an artifact can be
        # audited or reproduced. Flows into manifest metadata -> registry
        # metrics via read_manifest.
        "provenance": build_provenance(
            db_specs=db_specs,
            cache_path=ohlcv_cache_path,
            candles_map=candles_map,
            entry_rows=entry_rows,
            pos_rows=pos_rows,
            jev_cache_path=jev_cache_path,
            jev_stats=jev_stats,
            tf_override=tf_override,
            entry_label_mode=args.entry_label,
            tp_barrier=args.tp_barrier,
            sl_barrier=args.sl_barrier,
            physics_path=Path(
                os.environ.get("TRADER_S1_PHYSICS_CONFIG")
                or (REPO_ROOT / "config" / "physics.yaml")
            ),
            physics_bias=float(cfg.entry_directional_logit_bias),
            use_teacher=not args.no_teacher,
        ),
    }
    model.metadata = holdout_report
    out_dir = model.save(out_path)

    print(f"\n=== TRADER-S1 ({args.timeframe}) CALIBRATION & UNSEEN HOLDOUT REPORT ===")
    print(json.dumps(holdout_report, indent=2))
    try:
        shown_out = out_dir.relative_to(REPO_ROOT)
    except ValueError:
        shown_out = out_dir
    print(f"Saved calibrated model artifact -> {shown_out}")


if __name__ == "__main__":
    main()
