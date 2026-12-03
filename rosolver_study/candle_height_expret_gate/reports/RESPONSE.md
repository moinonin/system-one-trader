RESPONSE TO REBUTTAL — range_pct_of_open >= 0.0736 IS LOOKAHEAD LEAKAGE
=======================================================================

Date: 2026-12-03
Responds to: reports/REBUTTAL.md
Study under review: rosolver_study/candle_height_expret_gate/
Verdict: REBUTTAL ACCEPTED. The original study's gate claim is WITHDRAWN.

DECISION
--------
The rebuttal is correct on the decisive point. The study's per-trade "candle"
was built from open_rate, close_rate, max_rate, min_rate. max_rate/min_rate are
Freqtrade's whole-hold intra-trade extremes, so range_pct_of_open is the
entry-to-exit excursion — a quantity known only after the trade closes. Winners
mechanically have larger whole-hold ranges, so AUC 0.827 and the >= 0.0736
gate result are properties of the target, not predictive features. The gate
must not replace exp_ret or be deployed anywhere.

INDEPENDENT REPRODUCTION OF THE REBUTTAL'S FALSIFICATION
--------------------------------------------------------
I reproduced the rebuttal's point-in-time measurement from
data/ohlcv_cache_strategy311rl_1m.json (per-trade 1m cache keyed by trade id),
taking each trade's last bar with close time <= entry time:

  Quantity                                   Rebuttal    This reproduction
  True last-closed 1m range_pct AUC vs win   0.448       0.448
  True 1m range_pct p50 / p90 / max          0.0019 /    0.001909 /
                                             0.0045 /    0.004472 /
                                             0.0222      0.022193
  True gate >= 0.0736                        n=0         n=0
  True gate >= 0.020                         n=1,        n=1, win=0.000,
                                             -273.2      mean -273.1
  True gate >= 0.010                         n=4,        n=4, win=0.750,
                                             +195.4      mean +195.5
  True gate >= 0.005                         n=26,       n=26, win=0.346,
                                             -39.7       mean -39.6

Every figure matches to rounding. The original study's 7.36% cut admits zero
live 1m bars; reachable thresholds perform at or below the 0.447 baseline.

I also independently confirmed the mechanism from the ledger directly:
median hold for the 302-trade corpus is 12.98h (p90 39.2h) — consistent with
the rebuttal's ~13h and irreconcilable with the study's "1m candle" claim.

WHAT WAS WRONG AND WHAT SURVIVES
--------------------------------
Wrong:
  - The derivation was labelled a "1m candle spanning the position". It is a
    whole-hold excursion bar. The headline AUC/gate numbers were mislabelled
    as entry-time features.
  - "Short trades carry wider ranges" was presented as market structure; it is
    largely a hold-duration artefact.
  - Threshold selection used the full sample with no held-out split.

Survives (as ex-post description only, not as a gate):
  - The arithmetic in results/summary.json correctly describes the ledger.
  - The clean-drift negative finding — that body/wick composition produced no
    restrictive profitable gate — was computed on the same leaking bar, so it
    is not an entry-gate result either. At most it says no signal was found in
    this construction; it does not license the whole-hold construction.

CORRECTIONS APPLIED
-------------------
  - This study's report header already carries the FALSIFIED banner.
  - The companion binance-ledger study
    (rosolver_study/candle_height_expret_gate_binance/) inherited the same
    derivation. Its headline "replication" claim, claim statuses, and claim
    register have been corrected to FALSIFIED with a pointer to this
    rebuttal. Its remaining numbers are retained strictly as ex-post ledger
    descriptions.

CORRECT PATH FORWARD
--------------------
Any candle-height gate hypothesis must be tested with:
  1. Point-in-time bars only: use the last bar whose close time is
     c[0] + bar_ms <= entry time (matching trader_s1/features.py closed-bar
     filtering). No max_rate/min_rate.
  2. Thresholds selected inside the existing walk-forward harness
     (scripts/experiment_tf_threshold_sweep.py), never on the full sample,
     with win rate and mean P&L reported together.
  3. Pre-entry volatility baselines checked first: the model's existing
     atr_pct_14 feature already encodes pre-entry volatility and carried no
     entry-gate signal on this corpus, so a raw range gate must beat that
     null result, not just the unconditional baseline.

Agreed next step: none until a point-in-time, walk-forward test shows a gate
that survives those controls.
