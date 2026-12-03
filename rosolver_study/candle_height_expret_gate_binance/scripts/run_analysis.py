"""Replicate the candle-height / exp_ret-gate study on tradesv3binance.sqlite.

Standalone study: reads only the source ledger and writes beneath this study's
leaf directory. No production modules, live databases, or shared study state are
modified.

The source does not contain OHLCV for the entry candle or model exp_ret. As in
the first study, each trade is represented by its entry-to-exit excursion bar:
open=open_rate, close=close_rate, high=max_rate, low=min_rate. Realised P&L is
the surrogate target. Gate thresholds are selected in-sample with a 201-point
grid; the first study's range threshold (0.0736) is also evaluated unchanged as
a transfer check.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DB = Path(os.environ.get("STUDY_DB", REPO / "docs" / "tradesv3binance.sqlite"))
DATA = ROOT / "data"
OUT = ROOT / "results"
FIG = ROOT / "figures"
CLAIMS = ROOT / "claims"
for directory in (DATA, OUT, FIG, CLAIMS, ROOT / "reports"):
    directory.mkdir(parents=True, exist_ok=True)

REFERENCE_RANGE_THRESHOLD = 0.0736
MIN_RANGE_GATE_N = 25
MIN_SCORE_GATE_N = 20
GRID_POINTS = 201
NUM_COLS = [
    "body", "range", "upper_wick", "lower_wick", "upper_wick_pct",
    "lower_wick_pct", "wick_ratio", "body_ratio", "range_pct_of_open",
    "price_level",
]


def finite(value):
    """Convert numpy scalars/non-finite values to strict JSON values."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def gate_stats(frame: pd.DataFrame, mask: pd.Series) -> dict | None:
    sub = frame.loc[mask]
    if sub.empty:
        return None
    return {
        "n": int(len(sub)),
        "win_rate": finite(sub["win"].mean()),
        "mean_pnl": finite(sub["realized_profit"].mean()),
        "median_pnl": finite(sub["realized_profit"].median()),
        "total_pnl": finite(sub["realized_profit"].sum()),
    }


def baseline_stats(frame: pd.DataFrame) -> dict:
    result = gate_stats(frame, pd.Series(True, index=frame.index))
    assert result is not None
    result["n_wins"] = int(frame["win"].sum())
    result["n_losses"] = int((1 - frame["win"]).sum())
    return result


def gate_sweep(frame: pd.DataFrame, column: str, min_n: int) -> dict:
    """Select highest win rate among positive-mean-P&L gates with n >= min_n."""
    rows = []
    values = frame[column].astype(float)
    for threshold in np.linspace(values.min(), values.max(), GRID_POINTS):
        stats = gate_stats(frame, values >= threshold)
        if stats is not None:
            stats["threshold"] = float(threshold)
            rows.append(stats)
    sweep = pd.DataFrame(rows)
    eligible = sweep.loc[(sweep["mean_pnl"] > 0) & (sweep["n"] >= min_n)].copy()
    supported = sweep.loc[sweep["n"] >= min_n].copy()

    def record(row) -> dict | None:
        return None if row is None else {k: finite(v) for k, v in row.to_dict().items()}

    best = None
    widest = None
    candidates = []
    if not eligible.empty:
        ranked = eligible.sort_values(["win_rate", "n", "total_pnl"], ascending=False)
        best = record(ranked.iloc[0])
        widest = record(eligible.sort_values(["n", "total_pnl"], ascending=False).iloc[0])
        unique = ranked.drop_duplicates(subset=["n", "win_rate", "mean_pnl", "total_pnl"])
        candidates = [record(row) for _, row in unique.head(8).iterrows()]

    best_supported = None
    if not supported.empty:
        best_supported = record(
            supported.sort_values(["win_rate", "n", "total_pnl"], ascending=False).iloc[0]
        )
    return {
        "column": column,
        "comparison": ">=",
        "grid_points": GRID_POINTS,
        "min_n": min_n,
        "selection": "maximum win_rate among mean_pnl > 0 and n >= min_n; ties by n then total_pnl",
        "best": best,
        "widest_positive_mean_pnl": widest,
        "best_supported_regardless_of_mean_pnl": best_supported,
        "top_candidates": candidates,
        "eligible_gate_count": int(len(eligible)),
    }


def auc(frame: pd.DataFrame, column: str) -> float | None:
    if frame["win"].nunique() < 2 or frame[column].nunique() < 2:
        return None
    return finite(roc_auc_score(frame["win"], frame[column].astype(float)))


def compact_group_analysis(frame: pd.DataFrame) -> dict:
    result = {
        "baseline": baseline_stats(frame),
        "range_pct_auc": auc(frame, "range_pct_of_open"),
        "body_ratio_auc": auc(frame, "body_ratio"),
        "wick_ratio_auc": auc(frame, "wick_ratio"),
        "range_gate": gate_sweep(frame, "range_pct_of_open", MIN_RANGE_GATE_N),
        "transferred_reference_gate": gate_stats(
            frame, frame["range_pct_of_open"] >= REFERENCE_RANGE_THRESHOLD
        ),
    }
    if result["transferred_reference_gate"] is not None:
        result["transferred_reference_gate"]["threshold"] = REFERENCE_RANGE_THRESHOLD
    return result


# 1. Extract and derive.
with sqlite3.connect(DB) as connection:
    source_rows = connection.execute(
        "SELECT id, pair, strategy, timeframe, open_date, close_date, is_short, "
        "open_rate, close_rate, max_rate, min_rate, stop_loss_pct, realized_profit "
        "FROM trades"
    ).fetchall()

rows = []
dropped = 0
for (
    trade_id, pair, strategy, timeframe, open_date, close_date, is_short,
    open_rate, close_rate, high, low, stop_loss_pct, pnl,
) in source_rows:
    if high is None or low is None or open_rate in (None, 0) or close_rate is None or pnl is None:
        dropped += 1
        continue
    body = abs(close_rate - open_rate)
    price_range = high - low
    upper_wick = max(high, open_rate, close_rate) - max(open_rate, close_rate)
    lower_wick = min(open_rate, close_rate) - low
    rows.append({
        "id": int(trade_id),
        "pair": pair,
        "strategy": strategy,
        "timeframe": int(timeframe),
        "open_date": open_date,
        "close_date": close_date,
        "is_short": int(is_short),
        "direction": 1 if close_rate > open_rate else -1,
        "open": float(open_rate),
        "high": float(high),
        "low": float(low),
        "close": float(close_rate),
        "body": float(body),
        "range": float(price_range),
        "upper_wick": float(upper_wick),
        "lower_wick": float(lower_wick),
        "upper_wick_pct": float(upper_wick / price_range) if price_range else 0.0,
        "lower_wick_pct": float(lower_wick / price_range) if price_range else 0.0,
        "wick_ratio": float((upper_wick + lower_wick) / price_range) if price_range else 0.0,
        "body_ratio": float(body / price_range) if price_range else 0.0,
        "range_pct_of_open": float(price_range / abs(open_rate)),
        "price_level": float(np.log10(abs(open_rate))),
        "stop_loss_pct": float(stop_loss_pct) if stop_loss_pct is not None else np.nan,
        "realized_profit": float(pnl),
        "win": int(pnl > 0),
        "log_pnl": float(np.sign(pnl) * np.log1p(abs(pnl))),
    })

df = pd.DataFrame(rows)
if df.empty:
    raise RuntimeError("No usable trades")
df["clean_drift_score_raw"] = df["direction"] * df["body_ratio"] - df["wick_ratio"]
df["clean_drift_score"] = (
    (df["clean_drift_score_raw"] - df["clean_drift_score_raw"].mean())
    / (df["clean_drift_score_raw"].std() + 1e-9)
)
df.to_csv(DATA / "trade_features.csv", index=False)

# 2. Feature diagnostics.
baseline = baseline_stats(df)
desc = {}
correlations = {}
for column in NUM_COLS:
    desc[column] = {
        "n_wins": int(df["win"].sum()),
        "n_losses": int((1 - df["win"]).sum()),
        "mean_win": finite(df.loc[df["win"] == 1, column].mean()),
        "mean_loss": finite(df.loc[df["win"] == 0, column].mean()),
        "median_win": finite(df.loc[df["win"] == 1, column].median()),
        "median_loss": finite(df.loc[df["win"] == 0, column].median()),
    }
    correlations[column] = {
        "pearson_with_win": finite(df[column].astype(float).corr(df["win"])),
        "auc": auc(df, column),
    }

# 3. Same gate families as the first study, plus subgroup and transfer checks.
range_gate = gate_sweep(df, "range_pct_of_open", MIN_RANGE_GATE_N)
raw_range_gate = gate_sweep(df, "range", MIN_RANGE_GATE_N)
body_gate = gate_sweep(df, "body_ratio", MIN_RANGE_GATE_N)
score_gate = gate_sweep(df, "clean_drift_score", MIN_SCORE_GATE_N)
transferred = gate_stats(df, df["range_pct_of_open"] >= REFERENCE_RANGE_THRESHOLD)
if transferred is not None:
    transferred["threshold"] = REFERENCE_RANGE_THRESHOLD

subgroups = {}
for keys, group in df.groupby(["strategy", "timeframe"], sort=True):
    strategy, timeframe = keys
    subgroups[f"{strategy}|{timeframe}m"] = compact_group_analysis(group)

side = {}
for is_short, group in df.groupby("is_short", sort=True):
    side["short" if is_short else "long"] = {
        "n": int(len(group)),
        "win_rate": finite(group["win"].mean()),
        "mean_pnl": finite(group["realized_profit"].mean()),
        "range_pct_mean": finite(group["range_pct_of_open"].mean()),
        "range_pct_median": finite(group["range_pct_of_open"].median()),
        "range_pct_std": finite(group["range_pct_of_open"].std()),
    }

summary = {
    "study": "candle_height_expret_gate_binance",
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "source": {
        "path": "docs/tradesv3binance.sqlite",
        "rows_in_trades": len(source_rows),
        "usable_rows": int(len(df)),
        "dropped_rows": dropped,
        "pairs": int(df["pair"].nunique()),
        "strategies": sorted(df["strategy"].unique().tolist()),
        "timeframes": sorted(int(v) for v in df["timeframe"].unique()),
        "open_date_min": str(df["open_date"].min()),
        "open_date_max": str(df["open_date"].max()),
    },
    "derivation": {
        "bar": "entry-to-exit excursion bar, not necessarily one entry candle",
        "entry_time_usable": False,
        "availability_caveat": "max_rate/min_rate are known only after the trade; results are ex-post diagnostics, not an executable entry-time gate",
        "open": "open_rate",
        "close": "close_rate",
        "high": "max_rate",
        "low": "min_rate",
        "target": "win = realized_profit > 0; realised P&L is a surrogate because model exp_ret is absent",
        "range_pct_of_open": "(max_rate - min_rate) / abs(open_rate)",
        "clean_drift_score": "zscore(direction * body_ratio - wick_ratio)",
    },
    "method": {
        "threshold_grid_points": GRID_POINTS,
        "thresholds_selected_in_sample": True,
        "held_out_split": False,
        "reference_transfer_threshold": REFERENCE_RANGE_THRESHOLD,
    },
    "baseline": baseline,
    "best_clean_drift_gate": score_gate,
    "best_body_ratio_gate": body_gate,
    "best_range_pct_gate": range_gate,
    "best_raw_range_gate": raw_range_gate,
    "transferred_rotich_range_gate": transferred,
    "feature_group_stats": desc,
    "feature_correlations": correlations,
    "strategy_timeframe_breakdown": subgroups,
    "side_range_pct": side,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

# 4. Figures.
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for axis, column, title in [
    (axes[0], "body_ratio", "Body / range by outcome"),
    (axes[1], "wick_ratio", "Wick contamination by outcome"),
    (axes[2], "range_pct_of_open", "Range / open by outcome"),
]:
    axis.boxplot(
        [df.loc[df["win"] == 1, column], df.loc[df["win"] == 0, column]],
        tick_labels=["win", "loss"], showmeans=True,
    )
    axis.set_title(title)
    axis.set_xlabel("outcome")
    axis.set_ylabel(column)
fig.tight_layout()
fig.savefig(FIG / "candle_features_by_win.png", dpi=120)
plt.close(fig)

fig, axis = plt.subplots(figsize=(6, 3.6))
means = df.groupby("win")["clean_drift_score"].mean()
axis.bar(["loss", "win"], [means.get(0, 0), means.get(1, 0)], color=["#9aa5b1", "#2f6db3"])
axis.axhline(0, color="black", linewidth=0.8)
axis.set_title("Mean clean-drift score by outcome")
axis.set_ylabel("mean z-scored score")
fig.tight_layout()
fig.savefig(FIG / "score_by_win.png", dpi=120)
plt.close(fig)

# Recreate the range sweep solely for plotting; selection remains in summary.
plot_rows = []
for threshold in np.linspace(df["range_pct_of_open"].min(), df["range_pct_of_open"].max(), GRID_POINTS):
    stats = gate_stats(df, df["range_pct_of_open"] >= threshold)
    if stats is not None and stats["n"] >= MIN_RANGE_GATE_N:
        plot_rows.append({"threshold": threshold, **stats})
plot_df = pd.DataFrame(plot_rows)
fig, axis = plt.subplots(figsize=(8, 4.2))
axis.plot(plot_df["threshold"], plot_df["win_rate"], color="#2f6db3", label="win rate")
axis.axhline(baseline["win_rate"], color="#9aa5b1", linestyle="--", label="baseline win rate")
axis.axvline(REFERENCE_RANGE_THRESHOLD, color="#c25e10", linestyle=":", label="first-study threshold")
axis.set_xlabel("range_pct_of_open gate (>=)")
axis.set_ylabel("win rate")
axis.set_ylim(0, 1.02)
axis2 = axis.twinx()
axis2.plot(plot_df["threshold"], plot_df["n"], color="#667085", alpha=0.55, label="eligible trades")
axis2.set_ylabel("eligible trades")
axis.set_title("In-sample range gate sweep (n >= 25)")
handles1, labels1 = axis.get_legend_handles_labels()
handles2, labels2 = axis2.get_legend_handles_labels()
axis.legend(handles1 + handles2, labels1 + labels2, loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "range_gate_sweep.png", dpi=120)
plt.close(fig)

# 5. Claim register, populated from the same computed results.
claim_common = {
    "status": "Falsified (lookahead leakage)",
    "source": "docs/tradesv3binance.sqlite",
    "target": "realized_profit (surrogate; model exp_ret absent)",
    "held_out_split": False,
    "entry_time_usable": False,
    "availability_caveat": (
        "max_rate/min_rate are whole-hold post-entry extremes; winners "
        "mechanically have larger ranges. See "
        "rosolver_study/candle_height_expret_gate/reports/REBUTTAL.md and "
        "reports/RESPONSE.md. Metrics are ex-post ledger descriptions only; "
        "do not deploy as an entry-time gate."
    ),
}
claim_payloads = {
    "claim_height_gate_audit.json": {
        "id": "SR_01_height_gate",
        "kind": "empirical_gate_audit",
        **claim_common,
        "equation": "range_pct_of_open = (max_rate - min_rate) / abs(open_rate)",
        "metrics": {
            "auc": correlations["range_pct_of_open"]["auc"],
            "baseline": baseline,
            "best_gate": range_gate["best"],
            "transferred_reference_gate": transferred,
        },
        "evidence": "See results/summary.json and figures/range_gate_sweep.png. Threshold scan is in-sample.",
    },
    "claim_clean_drift_gate.json": {
        "id": "SR_02_clean_drift_gate",
        "kind": "empirical_gate_audit",
        **claim_common,
        "equation": "clean_drift_score = zscore(direction * body_ratio - wick_ratio)",
        "metrics": score_gate,
        "evidence": "Best supported window is reported even when its mean P&L is not positive.",
    },
    "claim_candle_split.json": {
        "id": "SR_03_candle_split",
        "kind": "empirical_feature_audit",
        **claim_common,
        "equation": "body=abs(close-open); range=high-low; wick_ratio=(upper_wick+lower_wick)/range",
        "metrics": correlations,
        "evidence": "AUC and point-biserial correlation against realised win/loss; per-group statistics in results/summary.json.",
    },
}
for filename, payload in claim_payloads.items():
    (CLAIMS / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

manifest = f"""study_title: Candle-Height Feature Audit & exp_ret Gate Discovery (Binance ledger)
source_reference: docs/tradesv3binance.sqlite
version: '1.0'
status: falsified_lookahead_leakage
claims:
- id: SR_01_height_gate
  kind: empirical_gate_audit
  file: claim_height_gate_audit.json
- id: SR_02_clean_drift_gate
  kind: empirical_gate_audit
  file: claim_clean_drift_gate.json
- id: SR_03_candle_split
  kind: empirical_feature_audit
  file: claim_candle_split.json
"""
(CLAIMS / "manifest.yaml").write_text(manifest)

print(json.dumps({
    "source": summary["source"],
    "baseline": baseline,
    "range_pct_auc": correlations["range_pct_of_open"]["auc"],
    "body_ratio_auc": correlations["body_ratio"]["auc"],
    "wick_ratio_auc": correlations["wick_ratio"]["auc"],
    "best_range_pct_gate": range_gate["best"],
    "widest_range_pct_gate": range_gate["widest_positive_mean_pnl"],
    "transferred_rotich_range_gate": transferred,
    "best_clean_drift_gate": score_gate["best"],
    "best_supported_clean_drift_window": score_gate["best_supported_regardless_of_mean_pnl"],
    "subgroups": {
        key: {
            "n": value["baseline"]["n"],
            "win_rate": value["baseline"]["win_rate"],
            "mean_pnl": value["baseline"]["mean_pnl"],
            "range_pct_auc": value["range_pct_auc"],
            "best_range_gate": value["range_gate"]["best"],
            "transferred_gate": value["transferred_reference_gate"],
        }
        for key, value in subgroups.items()
    },
}, indent=2, allow_nan=False))
