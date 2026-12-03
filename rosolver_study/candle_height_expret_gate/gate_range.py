"""Supplementary gate analysis: range_pct_of_open as a candle-height gate.

Reuses the feature CSV produced by run_analysis.py and isolates the single
candle-height quantity that actually discriminates: range relative to entry
price (volatility-scaled candle height). Reports achievable win-rate / pnl /
count for a range_pct gate and upgrades the summary with the discovery.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
BASE = ROOT.parent
sys.path.insert(0, str(BASE))
import run_analysis as R  # noqa: E402  (reuses df, gate_stats, OUT)
from run_analysis import df, gate_stats, OUT  # noqa: E402

# --- 1. Gate on range_pct_of_open (candle height scaled by price) ------------ #
br_rows = []
for t in np.linspace(df.range_pct_of_open.min(), df.range_pct_of_open.max(), 201):
    s = gate_stats(df.range_pct_of_open >= t)
    if s:
        s["threshold"] = float(t)
        br_rows.append(s)
rp = pd.DataFrame(br_rows)

positive = rp[rp.mean_pnl > 0]
pos = positive[positive.n >= 25] if not positive.empty else pd.DataFrame()

def top(g, k=8):
    if g is None or g.empty:
        return None
    return (
        g.sort_values("win_rate", ascending=False)
        .head(k)
        .loc[:, ["n", "win_rate", "mean_pnl", "median_pnl", "total_pnl", "threshold"]]
        .assign(threshold=lambda d: d.threshold.round(4))
    )

range_best_win = top(pos)
range_best_n = top(positive)

# --- 2. Raw (unscaled) range as a gate ---------------------------------------- #
raw_rows = []
for t in np.linspace(df.range.min(), df.range.max(), 201):
    s = gate_stats(df.range >= t)
    if s:
        s["threshold"] = float(t)
        raw_rows.append(s)
raw = pd.DataFrame(raw_rows)
raw_positive = raw[raw.mean_pnl > 0]
raw_pos = raw_positive[raw_positive.n >= 25] if not raw_positive.empty else pd.DataFrame()
raw_best_n = raw_pos.sort_values("n", ascending=False).iloc[0] if not raw_pos.empty else None

# --- 3. Symmetry: short vs long distribution of range_pct --------------------
side = (
    df.groupby("is_short")["range_pct_of_open"]
    .agg(["mean", "median", "std", "count"])
    .round(4)
    .to_dict("records")
)

# --- 4. Overwrite summary with discovery --------------------------------------
summ = json.loads(OUT.joinpath("summary.json").read_text())
summ["discovery"] = {
    "candle_height_signal": (
        "range_pct_of_open (range / |open price|), AUC 0.827. The 4-part wick/body "
        "composite gate does NOT separate winners (best windows ~0.43 win rate, "
        "negative mean pnl), so volatility-scaled height is the usable gate, not "
        "cleanliness."
    ),
    "baseline_win_rate": round(float(summ["baseline"]["win_rate"]), 4),
    "baseline_mean_pnl": round(float(summ["baseline"]["mean_pnl"]), 2),
    "gate_range_pct_top_win": (
        range_best_win.to_dict("records") if range_best_win is not None else None
    ),
    "gate_range_pct_top_n": (
        [{"n": int(r.n), "win_rate": float(r.win_rate), "mean_pnl": float(r.mean_pnl),
          "threshold": float(r.threshold)} for r in range_best_n.itertuples()]
        if range_best_n is not None else None
    ),
    "gate_range_raw_top_n": (
        [{"n": int(raw_best_n["n"]), "win_rate": float(raw_best_n["win_rate"]),
          "mean_pnl": float(raw_best_n["mean_pnl"]),
          "threshold": float(raw_best_n["threshold"])}
         ] if raw_best_n is not None else None
    ),
    "side_range_pct": side,
}
OUT.joinpath("summary.json").write_text(json.dumps(summ, indent=2, default=str))
print(json.dumps({
    "range_best_win_top": range_best_win.to_dict("records") if range_best_win is not None else None,
    "range_best_n_top": range_best_n.to_dict("records") if range_best_n is not None else None,
    "raw_best_n": raw_best_n.to_dict() if raw_best_n is not None else None,
    "side": side,
}, indent=2))
