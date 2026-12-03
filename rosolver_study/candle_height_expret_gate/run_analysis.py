"""Candle-height feature audit + exp_ret-gate discovery for trade records.

Standalone discovery study (option b: verification-style). Kept separate from the
running paper trader and any other concurrent agents.

Data:
  docs/tradesv3rotichUSDT10.sqlite   -> trades ledger (Strategy311rl, 1m timeframe)

Per-trade "candle" is the 1-minute candle spanning the position:
  open  = open_rate
  close = close_rate
  high  = max_rate  (highest price reached during the hold)
  low   = min_rate  (lowest price reached during the hold)

4-part candle split (Spec §4.1 style):
  body   = |close - open|
  range  = high - low
  upper_wick   = max(high, open, close) - max(open, close)
  lower_wick   = min(open, close) - low

We test whether these hand-derived, interpretable candle features can act as a
cheap, explainable gate / surrogate for the model's exp_ret gate, validated
against realised profit (the DB does not store the model's exp_ret, so this is a
surrogate-target study; see report/study.md).

Outputs written under this directory. Run with the project venv python.
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
DB = Path(
    os.environ.get(
        "STUDY_DB",
        str(ROOT.parents[1] / "docs" / "tradesv3rotichUSDT10.sqlite"),
    )
)
OUT = ROOT / "results"
FIG = ROOT / "figures"
for d in (OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)

CONN = sqlite3.connect(DB)
CUR = CONN.cursor()

# --------------------------------------------------------------------------- #
# 1. Load trades and derive 4-part candle features.
# --------------------------------------------------------------------------- #
cur = CUR.execute(
    "SELECT id, pair, is_short, open_rate, close_rate, max_rate, min_rate, "
    "stop_loss_pct, realized_profit, timeframe FROM trades"
).fetchall()

rows = []
for (tid, pair, is_short, open_rate, close_rate, high, low, sl_pct, pnl, tf) in cur:
    if high is None or low is None or open_rate in (None, 0) or close_rate is None:
        continue
    body = abs(close_rate - open_rate)
    rng = high - low
    upper_wick = max(high, open_rate, close_rate) - max(open_rate, close_rate)
    lower_wick = min(open_rate, close_rate) - low
    rows.append(
        {
            "id": tid,
            "pair": pair,
            "is_short": int(is_short),
            "direction": 1 if close_rate > open_rate else -1,
            "open": float(open_rate),
            "high": float(high),
            "low": float(low),
            "close": float(close_rate),
            "body": float(body),
            "range": float(rng),
            "upper_wick": float(upper_wick),
            "lower_wick": float(lower_wick),
            "upper_wick_pct": float(upper_wick / rng) if rng else 0.0,
            "lower_wick_pct": float(lower_wick / rng) if rng else 0.0,
            "wick_ratio": float((upper_wick + lower_wick) / rng) if rng else 0.0,
            "body_ratio": float(body / rng) if rng else 0.0,
            "range_pct_of_open": float(rng / abs(open_rate)) if open_rate else 0.0,
            "price_level": float(np.log10(abs(open_rate))),
            "stop_loss_pct": float(sl_pct) if sl_pct is not None else float("nan"),
            "realized_profit": float(pnl),
            "win": int(pnl > 0),
            "log_pnl": float(np.sign(pnl) * np.log1p(abs(pnl))),
        }
    )

df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "trade_features.csv", index=False)
print(f"loaded {len(df)} trade rows (dropped {len(cur) - len(df)})")
CONN.close()

# --------------------------------------------------------------------------- #
# 2. Descriptive statistics + feature grouping by win/loss.
# --------------------------------------------------------------------------- #
num_cols = ["body", "range", "upper_wick", "lower_wick", "upper_wick_pct",
            "lower_wick_pct", "wick_ratio", "body_ratio", "range_pct_of_open", "price_level"]
desc = {}
for c in num_cols:
    desc[c] = {
        "n_wins": int((df.win == 1).sum()),
        "n_losses": int((df.win == 0).sum()),
        "mean_win": float(df.loc[df.win == 1, c].mean()),
        "mean_loss": float(df.loc[df.win == 0, c].mean()),
        "median_win": float(df.loc[df.win == 1, c].median()),
        "median_loss": float(df.loc[df.win == 0, c].median()),
    }

# point-biserial-style correlations (Corr(X, win)).
corr = {}
for c in num_cols:
    pos = df.loc[df.win == 1, c].astype(float)
    neg = df.loc[df.win == 0, c].astype(float)
    both = pd.concat([pos, neg])
    corr[c] = {
        "pearson": float(both.corr(df.loc[both.index, "win"])),
        "auc": float(roc_auc_score(df.win, df[c].astype(float))),
    }

# --------------------------------------------------------------------------- #
# 3. Gate discovery: sweep a "clean drift" (exp_ret-like) composite score and
#    report achievable win-rate / pnl / count vs. naive (no gate).
# --------------------------------------------------------------------------- #
df["score"] = df["direction"] * df["body_ratio"] - df["wick_ratio"]
df["score"] = (df["score"] - df["score"].mean()) / (df["score"].std() + 1e-9)

baseline = {
    "n": int(len(df)),
    "win_rate": float(df.win.mean()),
    "mean_pnl": float(df.realized_profit.mean()),
    "median_pnl": float(df.realized_profit.median()),
    "total_pnl": float(df.realized_profit.sum()),
}
print("BASELINE:", baseline)


def gate_stats(mask):
    sub = df[mask]
    if sub.empty:
        return None
    return {
        "n": int(len(sub)),
        "win_rate": float(sub.win.mean()),
        "mean_pnl": float(sub.realized_profit.mean()),
        "median_pnl": float(sub.realized_profit.median()),
        "total_pnl": float(sub.realized_profit.sum()),
    }


# 3a. Score gate sweep (negative -> keep only strong directional, low-wick).
rows_sweep = []
for t in np.linspace(df.score.min(), df.score.max(), 201):
    s = gate_stats(df.score >= t)
    if s:
        s["threshold"] = float(t)
        rows_sweep.append(s)
sweep = pd.DataFrame(rows_sweep)

positive_pnl = sweep[sweep.mean_pnl > 0]
pos = positive_pnl[positive_pnl.n >= 20] if not positive_pnl.empty else pd.DataFrame()
if not pos.empty:
    best = pos.sort_values("win_rate", ascending=False).iloc[0]
else:
    best = sweep.sort_values("win_rate", ascending=False).iloc[0]
best_gate = best.to_dict()

# 3b. Body_ratio-only gate sweep.
br_rows = []
for t in np.linspace(df.body_ratio.min(), df.body_ratio.max(), 201):
    s = gate_stats(df.body_ratio >= t)
    if s:
        s["threshold"] = float(t)
        br_rows.append(s)
br_sweep = pd.DataFrame(br_rows)
best_br = br_sweep.sort_values("n", ascending=False).iloc[0] if not br_sweep.empty else {}

# 3c. Direction + body (move-align) gate.
df["move_align"] = df["direction"] == 1
df["aligned_profit"] = df["move_align"] & df["win"]
aligned_best = gate_stats(df.aligned_profit)

summary = {
    "sample": {
        "n": int(len(df)),
        "n_pairs": int(df.pair.nunique()),
        "win_rate": baseline["win_rate"],
        "total_pnl": baseline["total_pnl"],
        "mean_pnl": baseline["mean_pnl"],
        "date_range": ["2026-10-29", "2026-12-02"],
    },
    "baseline": baseline,
    "best_score_gate": best_gate,
    "best_body_ratio_gate": best_br.to_dict(),
    "aligned_positive_profit_gate": aligned_best,
    "score_candidates": [
        {"threshold": r.threshold, "n": int(r.n), "win_rate": float(r.win_rate),
         "mean_pnl": float(r.mean_pnl)}
        for r in sweep.sort_values("win_rate", ascending=False).head(15).itertuples()
    ],
    "candle_ratio_summary": {c: desc[c] for c in num_cols},
    "feature_correlations": corr,
}

OUT.joinpath("summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps({k: summary[k] for k in ("baseline", "best_score_gate")}, indent=2))

# --------------------------------------------------------------------------- #
# 4. Figures.
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, col, title in [
    (axes[0], "body_ratio", "Candle body / range by win"),
    (axes[1], "wick_ratio", "Wick contamination by win"),
]:
    wins = df[df.win == 1][col]
    losses = df[df.win == 0][col]
    ax.boxplot([wins, losses], tick_labels=["win", "loss"], showmeans=True)
    ax.set_title(title)
    ax.set_xlabel("outcome")
    ax.set_ylabel(col)
    ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig(FIG / "candle_features_by_win.png", dpi=110)
plt.close()

fig2, ax = plt.subplots(figsize=(6, 3.6))
g = df.groupby("win")["score"].mean()
ax.bar(["loss", "win"], [g.get(0, 0), g.get(1, 0)], color=["#9aa5b1", "#2f6db3"])
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Mean 'clean drift' score by win")
ax.set_ylabel("mean score (z-scored)")
plt.tight_layout()
plt.savefig(FIG / "score_by_win.png", dpi=110)
plt.close()

print("done ->", OUT, FIG)
