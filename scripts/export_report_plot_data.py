"""Export real Rosolver ODE trajectories and heuristic-vs-physics comparison tables for LaTeX PGFPlots."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trader_s1 import (  # noqa: E402
    compute_hourly_vol_rate,
    first_principles_excursion_bounds,
    first_principles_kelly_multiplier,
    load_physics_config,
)


def main() -> None:
    out_dir = REPO_ROOT / "docs" / "notes" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_physics_config()

    # 1. Export ODE trajectories (DOP853 & Radau) from Rosolver simulation artifacts
    for run_id, fname in (("ode_simulation_010", "ode_dop853.dat"), ("ode_simulation_011", "ode_radau.dat")):
        src = REPO_ROOT / "rosolver_study" / "simulations" / "results" / f"{run_id}.json"
        payload = json.loads(src.read_text(encoding="utf-8"))
        t_hrs = payload["result"]["t"]
        y_rows = payload["result"]["y"]
        lines = ["t_days W_over W_raw W_s1 sigma_m"]
        for t_h, row in zip(t_hrs, y_rows):
            lines.append(
                f"{t_h / 24.0:.4f} {row[0]:.4f} {row[1]:.4f} {row[2]:.4f} {row[3]:.6f}"
            )
        (out_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Export Heuristic vs. First-Principles SL/TP across ATR regimes (in %)
    atrs = np.linspace(0.002, 0.035, 34)
    exc_lines = ["atr_pct heur_sl fp_sl_2h fp_sl_16h heur_tp fp_tp_2h fp_tp_16h"]
    for a in atrs:
        heur_sl = float(np.clip(1.8 * a, 0.004, 0.12))
        heur_tp = float(np.clip(max(2.6 * a, heur_sl * 1.4), 0.006, 0.25))
        sl_2, tp_2 = first_principles_excursion_bounds(a, timeframe_mins=15.0, horizon_hr=2.0, cfg=cfg)
        sl_16, tp_16 = first_principles_excursion_bounds(a, timeframe_mins=15.0, horizon_hr=16.0, cfg=cfg)
        exc_lines.append(
            f"{a * 100:.4f} {heur_sl * 100:.4f} {sl_2 * 100:.4f} {sl_16 * 100:.4f} "
            f"{heur_tp * 100:.4f} {tp_2 * 100:.4f} {tp_16 * 100:.4f}"
        )
    (out_dir / "excursion_compare.dat").write_text("\n".join(exc_lines) + "\n", encoding="utf-8")

    # 3. Export binned empirical medians from real n=850 trades_physical.csv
    trades_csv = REPO_ROOT / "rosolver_study" / "trades_physical.csv"
    atr_list, mae_list, mfe_list = [], [], []
    with trades_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            w = float(row["W_stake"])
            if w <= 0:
                continue
            atr_list.append(float(row["A_atr"]) / w)
            mae_list.append(float(row["S_mae"]) / w)
            mfe_list.append(float(row["G_mfe"]) / w)
    atr_arr = np.array(atr_list)
    mae_arr = np.array(mae_list)
    mfe_arr = np.array(mfe_list)
    edges = np.quantile(atr_arr, np.linspace(0.0, 0.96, 9))
    bin_lines = ["atr_pct med_mae_pct med_mfe_pct"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (atr_arr >= lo) & (atr_arr <= hi)
        if np.sum(mask) >= 10:
            bin_lines.append(
                f"{float(np.median(atr_arr[mask])) * 100:.4f} "
                f"{float(np.median(mae_arr[mask])) * 100:.4f} "
                f"{float(np.median(mfe_arr[mask])) * 100:.4f}"
            )
    (out_dir / "empirical_bins.dat").write_text("\n".join(bin_lines) + "\n", encoding="utf-8")

    # 4. Export Heuristic vs. First-Principles Kelly stake multiplier across volatility & drawdown
    kel_lines = ["sigma_hr heur_stake fp_dd0 fp_dd10 fp_dd20"]
    prob_prof = 0.72
    exp_ret = 0.018
    heur_mult = float(np.clip((prob_prof - 0.42) / 0.35, 0.25, 1.5))
    for a in np.linspace(0.003, 0.045, 36):
        sig = compute_hourly_vol_rate(a, timeframe_mins=15.0)
        sl, tp = first_principles_excursion_bounds(a, timeframe_mins=15.0, horizon_hr=16.0, cfg=cfg)
        k0 = first_principles_kelly_multiplier(prob_prof, exp_ret, sl, tp, a, 15.0, 0.00, cfg=cfg)
        k10 = first_principles_kelly_multiplier(prob_prof, exp_ret, sl, tp, a, 15.0, 0.10, cfg=cfg)
        k20 = first_principles_kelly_multiplier(prob_prof, exp_ret, sl, tp, a, 15.0, 0.20, cfg=cfg)
        kel_lines.append(f"{sig:.5f} {heur_mult:.4f} {k0:.4f} {k10:.4f} {k20:.4f}")
    (out_dir / "kelly_compare.dat").write_text("\n".join(kel_lines) + "\n", encoding="utf-8")
    print(f"Exported plot tables -> {out_dir}")


if __name__ == "__main__":
    main()
