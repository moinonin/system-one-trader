ROSOLVER STUDY — CANDLE-HEIGHT / EXP_RET GATE REPLICATION
========================================================

Status: FALSIFIED 2026-12-03 — same derivation flaw as
        rosolver_study/candle_height_expret_gate/reports/REBUTTAL.md.
        This study's "range" is the whole-hold excursion (max_rate/min_rate),
        which is knowable only after the trade closes. Winners mechanically
        have larger whole-hold ranges, so the AUC/gate results below are
        target leakage, not predictive features. Do not deploy. The numbers
        are retained strictly as ex-post ledger descriptions.
Study: rosolver_study/candle_height_expret_gate_binance/
Source: docs/tradesv3binance.sqlite
Production code and live/shared trader state: unchanged

HEADLINE (SUPERSEDED BY FALSIFICATION)
--------------------------------------
The earlier "replication" claim is withdrawn. Whole-hold range AUC 0.830 and
the transferred 0.0736 gate (69.8% win rate, concentrated in Strategy312rl)
describe post-entry excursion, not entry-candle information. A point-in-time
reproduction on the first ledger (true last-closed 1m bar) showed AUC 0.448
and zero trades admitted at the 0.0736 threshold; the same mechanism applies
here, with median hold 23.2h versus the 1m/15m bar scale.

SAMPLE
------
Rows in trades table: 747
Usable closed rows:    723 (24 excluded for missing required fields; 24 had no
                       close_rate, 21 were marked open)
Pairs:                 57
Strategies/timeframes: Strategy305rl/15m, Strategy309rl/1m, Strategy312rl/1m
Open-date range:       2026-10-03 21:45:11 through 2026-12-01 02:48:57

Baseline, all 723 usable rows:
  Wins/losses:   282 / 441
  Win rate:      0.390041 (39.00%)
  Mean P&L:      +5.360238 USDT
  Median P&L:    -88.285297 USDT
  Total P&L:     +3875.451416 USDT

RANGE_PCT_OF_OPEN GATE
----------------------
Derivation:
  range_pct_of_open = (max_rate - min_rate) / abs(open_rate)

Discrimination:
  ROC-AUC, win vs loss: 0.830435
  Winner mean/median:   0.103231 / 0.089443
  Loser mean/median:    0.058114 / 0.042924

Transferred gate from the first study (threshold fixed at 0.0736, not refit):
  Eligible:       265 trades (185 wins)
  Win rate:       0.698113 (69.81%)
  Mean P&L:       +214.876146 USDT
  Median P&L:     +347.944099 USDT
  Total P&L:      +56942.178608 USDT

Best aggregate in-sample gate (201-point grid; n >= 25; positive mean P&L;
ranked by win rate, then count and total P&L):
  Threshold:      0.20240755
  Eligible:       25 trades (20 wins)
  Win rate:       0.800000 (80.00%)
  Mean P&L:       +930.987230 USDT
  Median P&L:     +1230.211615 USDT
  Total P&L:      +23274.680749 USDT

The 0.2024 optimum is a thin, in-sample window. The fixed 0.0736 transfer is
the more informative replication because its threshold was not tuned here.

STRATEGY / TIMEFRAME BREAKDOWN
------------------------------
Strategy312rl | 1m | n=498
  Baseline:             39.56% win; mean P&L +40.34
  Range AUC:            0.955765
  Transferred 0.0736:   n=126; 95.24% win; mean +486.94; median +410.63;
                        total +61354.96
  Best in-sample gate:  threshold 0.10883979; n=66; 100% win; mean +723.68

Strategy309rl | 1m | n=74
  Baseline:             40.54% win; mean P&L -29.49
  Range AUC:            0.762879
  Transferred 0.0736:   n=31; 61.29% win; mean +93.17; median +104.63;
                        total +2888.17
  Best in-sample gate:  threshold 0.07734097; n=25; 68.00% win; mean +131.64

Strategy305rl | 15m | n=151
  Baseline:             36.42% win; mean P&L -92.92
  Range AUC:            0.565909
  Transferred 0.0736:   n=108; 42.59% win; mean -67.60; median -287.87;
                        total -7300.95
  Best in-sample gate:  threshold 0.18170812; n=27; 48.15% win; mean +270.90;
                        median -234.59 (positive mean is outlier-driven)

The aggregate transferred gate's +56942.18 total is therefore not uniform:
Strategy312rl and Strategy309rl contribute +61354.96 and +2888.17, while
Strategy305rl contributes -7300.95.

OTHER CANDLE FEATURES
---------------------
Feature AUC against realised win/loss:
  body_ratio:       0.383329 (large body fraction associated with losses here)
  wick_ratio:       0.601832 (higher wick fraction associated with wins here)
  range_pct:        0.830435 (strongest aggregate feature)

The clean-drift score did not produce a restrictive positive-mean-P&L gate.
The only eligible supported window was the full 723-trade sample. The best
body_ratio gate retained 703/723 trades and changed baseline only marginally.
Raw, price-unscaled range also selected the full sample as its best supported
positive-mean-P&L gate. Unlike the first ledger, wick_ratio's AUC is above 0.5,
so the wick/body interpretation is not stable across datasets.

SIDE PROFILE
------------
Longs:  n=305; 29.51% win; mean P&L -96.58; range_pct median 0.047661
Shorts: n=418; 45.93% win; mean P&L +79.74; range_pct median 0.063010

VERIFICATION
------------
The analysis ran successfully with the project venv Python. Independent checks:
  - 723 derived rows matched the usable source count.
  - Five source rows were hand-recomputed and matched every core feature.
  - Baseline count, wins, mean P&L and total P&L were recomputed from SQLite.
  - The transferred gate was independently recomputed: 265 rows, 185 wins.
  - The best gate was independently recomputed: 25 rows, 20 wins.
  - Results JSON parses with strict JSON; all figures and claim files exist.
  - range_gate_sweep.png was visually checked and is readable.

LIMITATIONS
-----------
1. Post-entry leakage for live gating: max_rate/min_rate are future excursion
   values relative to entry. These results must not be deployed unchanged.
2. The source has no model exp_ret, so realised P&L is the surrogate target.
3. Threshold scans and reported performance use the same sample; no held-out
   split or confidence interval is claimed. Thin best windows are optimistic.
4. The ledger mixes strategies and timeframes. Aggregate results are dominated
   by Strategy312rl and should not be applied uniformly to Strategy305rl.
5. The derived bar spans entry to exit, not necessarily one 1m or 15m candle.
6. This study did not modify or join the live trader, production models, or the
   shared OHLCV caches.

ARTIFACTS
---------
  data/trade_features.csv
  results/summary.json
  results/run.log
  figures/candle_features_by_win.png
  figures/score_by_win.png
  figures/range_gate_sweep.png
  claims/manifest.yaml
  claims/claim_height_gate_audit.json
  claims/claim_clean_drift_gate.json
  claims/claim_candle_split.json
  scripts/run_analysis.py
  reports/study.md

RERUN
-----
From repository root:
  .venv/bin/python rosolver_study/candle_height_expret_gate_binance/scripts/run_analysis.py
