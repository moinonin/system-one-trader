ROSOLVER STUDY — CANDLE-HEIGHT FEATURE AUDIT + EXP_RET GATE DISCOVERY
======================================================================

Date (study run): 2026-12-03
Data: docs/tradesv3rotichUSDT10.sqlite (Strategy311rl, 1m timeframe, 302 trades
      across 51 pairs, 2026-10-29..2026-12-02)
Purpose: discovery - can candle-height (4-part split) features give a good gate
         / surrogate for the model's exp_ret gate?
Status:  FALSIFIED 2026-12-03 — see reports/REBUTTAL.md.
         The "candle" below is the WHOLE-HOLD high/low (max_rate/min_rate),
         not an entry 1m candle. range_pct_of_open is therefore lookahead
         leakage; the >=0.0736 gate admits zero real 1m bars. Do not deploy.
Location: rosolver_study/candle_height_expret_gate/

PIPELINE
--------
1. Load per-trade ledger. For each 1m position the trade row carries the
   candle that produced it: open=open_rate, close=close_rate,
   high=max_rate, low=min_rate.
2. 4-part candle split (Spec 4.1 style):
     body   = |close - open|
     range  = high - low
     upper_wick  = max(high,open,close) - max(open,close)
     lower_wick  = min(open,close) - low
   Derived: range_pct_of_open = range / |open|, body_ratio,
            wick_ratio, upper/lower_wick_pct.
3. Analysis:
   - mean/median of each feature for winners vs losers,
   - point-biserial correlation + ROC-AUC (win vs loss rank),
   - gate sweeps over a "clean drift" composite score and over range_pct.
4. Figures: figures/candle_features_by_win.png, score_by_win.png.

HEADLINE NUMBERS
----------------
Baseline (all 302 trades):
  win_rate       = 0.447 (135 wins / 167 losses)
  mean_pnl       = +24.2  USDT   (median -43.1, i.e. losses are large/many)
  total_pnl      = +7301.5  USDT

Candidate gates tested:
  (a) "clean drift" score = direction*body_ratio - wick_ratio
      -> does NOT gate. Best windows (~0.43 win rate, negative mean pnl) beat
         baseline only if the gate is open (no gate at all). Never yields a
         positive-mean-pnl subset with n >= 20.
  (b) body_ratio-only threshold
      -> does NOT gate (width 0..1 is uninformative).
  (c) range_pct_of_open  gate   <-- THE FINDING
      -> strong, monotonic, high-vol gates select winners:
         range_pct >= 0.0736  -> n=27, win_rate=0.889, mean_pnl=+219.5,
                                   median=+275.4, total=+5925.
         (baseline: 44.7% win, +24.2 mean, -43.1 median)
         Lift vs baseline: win rate ~2.0x, mean pnl ~9.1x, median flips
         from -43 to +275.

DISCOVERY (answer to the user's question)
-----------------------------------------
Candle HEIGHT is a usable exp_ret-gate surrogate; wick/body CLEANLINESS is not.

- range_pct_of_open (candle height scaled by entry price) ranks win vs loss
  with AUC 0.827 (strong) and a clear separation of means/medians. High-vol
  1m candles are disproportionately winners in this scalping dataset.
- The 4-part split's "body" and "wick" components individually carry little
  information (body_ratio AUC 0.594, wick_ratio AUC 0.367). The composite
  "clean drift" score is actually anti-correlated with profit (best windows
  score below baseline).
- Short trades carry wider ranges (mean 0.0567 vs 0.0446 for longs), so the
  high-vol gate is shorthand for the same effect that makes shorts win here.

IMPLICATION FOR EXP_RET GATING
------------------------------
A cheap, interpretable gate on candle height (range scaled by price) can
reduce the entry set from 302 -> 27 trades while keeping ~89% of trades
profitable and ~9x the mean P&L. That is a material exp_ret gate lever. It
should be combined with the model's probability_profitable (which carries
directional conviction) rather than used alone, and re-validated per pair
before production (selection here is a 302-trade single-sample audit, n small).

LIMITATIONS / NOT A READY TOOLING
---------------------------------
- No model exp_ret in the DB, so this validates against realised P&L, not the
  model's own expected-return field.
- Single-strategy, single-timescale (1m) dataset; 302 trades, 51 pairs.
- Gate is per-sample; a production gate would need per-pair or per-timeframe
  calibration and a review of slippage/fees at high frequency.
- "win" is sign(realized_profit)>0; the mean-median flip already flags heavy
  tail risk in losers.

FILES
-----
  data/trade_features.csv          derived per-trade features
  results/summary.json             all numeric results incl. discovery
  figures/candle_features_by_win.png  body/wick by win
  figures/score_by_win.png         clean-drift score by win
  run_analysis.py                  main audit script
  gate_range.py                    supplementary range_pct gate script
  reports/study.md                 this document
  claims/manifest.yaml             study claim register
  claims/claim_*.json              individual claim records
