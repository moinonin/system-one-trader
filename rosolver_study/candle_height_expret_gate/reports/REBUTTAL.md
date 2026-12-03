# Rebuttal — `range_pct_of_open >= 0.0736` is lookahead leakage, not a gate

**Date:** 2026-12-03
**Verdict:** Falsified. Do **not** replace `exp_ret` with this gate.

## What the study measured

`run_analysis.py` defines the "1m candle spanning the position" as:

```python
open  = open_rate     # entry price
close = close_rate    # exit price (hours later)
high  = max_rate      # highest price DURING THE WHOLE HOLD
low   = min_rate      # lowest price DURING THE WHOLE HOLD
```

`max_rate`/`min_rate` are Freqtrade's intra-trade extremes. Median hold for this
corpus is ~13h, so `range_pct_of_open = (max_rate - min_rate) / open_rate` is the
**whole-trade high-low excursion**, which is only knowable after the trade has
closed. It is not an entry-candle feature.

Winners mechanically have larger whole-hold ranges, so the AUC 0.827 / win rate
0.889 result is tautological.

## Reproduction and falsification (n=302, Strategy311rl)

| Quantity | Value |
|---|---|
| Whole-hold range_pct, AUC vs win | **0.827** (matches study) |
| Whole-hold gate `>= 0.0736` | n=27, win=0.889, mean_pnl=+219.5 (matches study) |
| **True last closed 1m candle** range_pct, AUC vs win | **0.448** (worse than random) |
| True 1m range_pct p50 / p90 / max | 0.0019 / 0.0045 / **0.0222** |
| True gate `>= 0.0736` | **n=0** |

At the proposed threshold the gate admits **zero** live 1m bars — the maximum
observed real entry-candle range is 2.2%, i.e. the 7.36% cut sits above anything
this market produces on a 1m candle. Deployed, it would silently abstain forever.

Lower, actually-reachable thresholds do not rescue it:

| True 1m gate | n | win rate | mean PnL |
|---|---|---|---|
| `>= 0.005` | 26 | 0.346 | −39.7 |
| `>= 0.010` | 4 | 0.750 | +195.4 (n=4, meaningless) |
| `>= 0.020` | 1 | 0.000 | −273.2 |

Baseline: win rate 0.447.

## Secondary issues

- The study itself conflates effect with cause: "high-vol gate is shorthand for
  shorts winning" is an artefact of longer holds producing wider ranges.
- `run_analysis.py` hardcodes an absolute user path (`STUDY_DB` default), which
  violates the repository path rule; it now resolves relative to the repo root.
- Single-sample threshold selection on 302 trades with no out-of-sample split.

## Correct way to test this hypothesis

Use point-in-time candles only (`c[0] + bar_ms <= open_ms`), take the last closed
bar, and evaluate inside the existing walk-forward harness
(`scripts/experiment_tf_threshold_sweep.py`) rather than on the full sample.
The existing `atr_pct_14` feature already encodes pre-entry volatility and
carried no entry-gate signal on this corpus.
