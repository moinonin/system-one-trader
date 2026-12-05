# Deep Audit — System 1 OHLCV Trader (`trader_s1`)

Date: 2026-12-05
Scope: the running paper trader (`make trade-start`), its live results in
`data/system1.db`, the entry/position decision model, the risk engine, and the
online-calibration requirements. Findings are ordered **backwards from the live
results** to the decisions that produced them.

---

## 1. Executive summary

The strategy did not "lose an edge" in a single step. It lost money through a
causal chain:

1. The **risk engine deadlocked** on `CONSECUTIVE_LOSSES_LIMIT` and silently
   stopped taking entries, so the last observable results are stale.
2. Before the deadlock, **57/57 positions exited through the Position Head
   after only 15–30 minutes**, an inference horizon the deployed artifact never
   saw during training.
3. Those rapid exits converted normal intra-trade noise into **fee-paying
   round trips**: −183.83 net PnL, of which 70.97 was fees, on 64,621.58 of
   turnover.
4. The entry side was **long-biased and overconfident**: 1,016 `GO_LONG` vs 19
   `GO_SHORT` signals, longs −210.47 vs shorts +26.64, and the 0.50 confidence
   bucket lost −182.36 over 22 trades.
5. **Correlated concentration** turned one bad market move into a cluster loss:
   16 correlated long trades closed between 00:45 and 01:30 on 2026-12-05, all
   losing (nine within eight seconds around 01:00).
6. **Decision-write amplification** masked all of this: ~206k decision rows in
   ~1.5 days (79 MB DB), because entry inference ran on every 5-second poll
   instead of once per closed bar.

The fixes in §5 remove the deadlock, restore a bar cadence, cap correlation,
keep the Position Head inside its trained horizon, remove the stale
directional prior, and add a GRG-driven online-calibration monitor that emits
a concrete recalibration request when calibration drifts. The Position Head
artifact still needs a retrain with early checkpoints (§6) before its early
hold behaviour can be trusted.

---

## 2. Live results (the starting point)

From `trades` where `is_open = 0`:

| Metric | Value |
|---|---|
| Closed trades | 57 |
| Wins | 24 (42.1%) |
| Net realised PnL | **−183.83** |
| Average per trade | −3.23 |
| Worst / best | −61.38 / +34.86 |
| Fees | 70.97 |
| Gross before fees | −112.86 |
| Turnover | 64,621.58 |
| Exit reasons | 57 × `model_exit`; **0** `stop_loss`, **0** `take_profit` |
| Holding time | 15–30 minutes (all trades) |

By day:

| Day | Trades | Wins | Net PnL |
|---|---|---|---|
| 2026-12-03 | 19 | 11 | +86.96 |
| 2026-12-04 | 21 | 12 | −43.11 |
| 2026-12-05 | 17 | 1 | −227.68 |

By side:

| Side | Trades | Wins | Net PnL |
|---|---|---|---|
| Long | 38 | 12 | −210.47 |
| Short | 19 | 12 | +26.64 |

The first day looked like an edge; it was a small sample of mostly shorts and
low-stake trades. The equity curve peaked near +87 and gave everything back in
the 2026-12-05 correlated long cluster.

### The deadlock

`system_config['trading.loop']` shows the process alive (PID 33699, started
2026-12-03 18:45, paper) with heartbeat through 2026-12-05 02:57, but
`last_error` is:

```
risk rejected FIL/USDC:USDC: CONSECUTIVE_LOSSES_LIMIT
```

The loop made 7,601 iterations and 190,593 decisions after the last trade. No
positions remain open, and every new signal is vetoed. The "results" after
2026-12-05 01:30 are therefore unobservable, not flat.

---

## 3. Causal chain, from results back to the decision model

### 3.1 Risk deadlock (root cause of the stale results)

`src/system1/risk/exposure.py::consecutive_losses` counted **every** closed
trade in the database and reset only on a win:

```python
for trade in closed:
    if profit <= 0: streak += 1
    else: streak = 0
```

Once the lifetime streak reached `max_consecutive_losses` (5), every new entry
was rejected. Because no entry could open, no win could occur, so the streak
could never reset. The limit is intended to pause trading after a losing run,
not to permanently halt it.

### 3.2 Position Head served far outside its training distribution

Every one of the 57 position decisions was `EXIT` (reason
`NEGATIVE_REMAINING_EDGE`, confidence 0.83–0.96, average
`expected_remaining_return` −0.058). The deployed artifact
(`models/trader_s1_15m`) was trained on checkpoints at **35% and 70% of each
completed trade**:

| Feature | Training | Live |
|---|---|---|
| `elapsed_minutes` | mean 733.4, std 474.3 | 15–30 |
| `elapsed_bars` | mean 49.3 | 1–2 |
| `partial_fill_ratio` | mean 0.30 | hardcoded 1.0 |
| `prior_avg_slippage_bps` | mean 0.133 | ≈2.0 (+4.3σ before the fix) |

The head was asked "should I exit?" at a horizon it had never seen, and its
out-of-sample EXIT rate is already 0.78. The answer was structurally `EXIT`,
regardless of the trade. That is why **no trade ever reached SL or TP**.

### 3.3 Fee drag from same-bar churn

Each trade pays 5.5 bps taker fee per side plus 2 bps adverse slippage per
side, i.e. ~15 bps round trip. With a 15-minute hold, the model must overcome
15 bps before it can earn anything. The realized gross of −112.86 plus 70.97
fees = −183.83 net. The median trade never had time to produce a move larger
than the cost.

### 3.4 Long bias and miscalibrated entry confidence

The runtime physics config applied a Bayes directional prior:

```yaml
directional_logit_bias: 0.563   # +0.2815 to GO_LONG, −0.2815 to GO_SHORT
```

The prior was fitted to a bear-market label imbalance in the Oct–Nov 2026
corpus. Live produced **1,016 `GO_LONG` vs 19 `GO_SHORT`** decisions, and
longs lost −210.47 while shorts made +26.64. The prior was pushing the model
against the live regime.

Entry calibration was also weak. Joining each trade to the entry decision that
opened it:

| Entry confidence | Trades | Wins | Net PnL |
|---|---|---|---|
| 0.40–0.50 | 34 | 18 | −26.15 |
| 0.50–0.60 | 22 | 5 | **−182.36** |
| 0.60–0.70 | 1 | 1 | +24.68 |

Higher predicted confidence did not mean higher realized PnL. The
`probability_profitable` buckets were similarly non-monotone: 37 trades below
0.40 lost −52.61, 14 trades above 0.90 lost −111.95, and the only 0.40–0.50
trade won +15.74.

Runtime gates were looser than the artifact's trained gates
(`min_prob_profitable` 0.25 vs 0.35 trained), and the `expected_return` buckets
show the model was most confident exactly where it lost most:

| Predicted E[R] | Trades | Wins | Net PnL |
|---|---|---|---|
| 0.004 | 25 | 16 | +97.06 |
| 0.024 | 12 | 1 | −150.11 |
| 0.074 | 4 | 2 | −45.37 |
| 0.149 | 3 | 1 | −86.39 |

The model's own E[R] ranking is inverted at the top of its range — an
online-calibration symptom, not just a threshold problem.

### 3.5 Correlated concentration

`max_open_positions: 26` and `max_total_exposure_pct: 99` allowed one slot per
symbol. Every pair is highly correlated crypto beta, so a single directional
move opened many positions at once. On 2026-12-05:

- 00:45 — 3 longs closed for −35.26
- 01:00 — 7 longs closed for −190.59 in eight seconds
- 01:15 — 4 longs closed for −25.92
- 01:30 — 1 long closed for −7.25

Nine entries at the same instant is not diversification; it is one leveraged
bet replicated across tickers.

### 3.6 Decision-write amplification

`process_candles` called `_evaluate_entry` on every poll for every symbol with
no open position. Because the loop polls every 5 seconds and only the *fill*
was deduplicated (via `_last_traded_candle`), the same closed bar was evaluated
over and over. Result: ~206k `system1_decisions` rows and a 79 MB DB in 1.5
days, most of them duplicates of the same unchanged bar. This also made the
risk-rejection loop expensive once the deadlock started.

---

## 4. Why online calibration is needed, and how it should work

### 4.1 Is it needed?

Yes. The audit shows drift on three independent axes at once:

- **Calibration drift**: predicted confidence/E[R] does not rank live outcomes
  (top E[R] bucket is the worst loser).
- **Regime drift**: the directional prior fitted on a bear-market corpus
  produced a long flood in a different regime.
- **Parameter drift**: runtime physics overrides (0.25 profitability gate,
  0.563 bias) were looser than the artifact's validated policy.

A static model cannot detect any of these. Retraining on a schedule is too slow
for a live system, and mutating thresholds by hand is not reproducible. Online
calibration is required to (a) detect drift from realized outcomes, (b) propose
specific parameter changes with evidence, and (c) log the decision so it is
auditable.

### 4.2 GRG early warning as the trigger

`grg` 0.2.9 is installed. The monitor uses its structural metrics rather than
raw PnL thresholds:

- `grg.calculate_moment_sgo_metrics(...)` over rolling chunks of trade returns
  gives `norm_alpha_s_sil` (structural net-utility alignment) and
  `rho_pn_sq` (win/loss co-occurrence fragility). A strategy can have positive
  average return and still be fragile when wins and losses cluster.
- `grg.EarlyWarningSystem` is fed a scale-free **calibration-integrity**
  stream, `alpha_t = 1 − ECE_t − rho_pn_sq_t`, clipped to `[0, 1]`. Its EMA
  velocity/momentum then flag a collapse before raw PnL fully breaks. This
  matches the intended use of the package: state-level boundary distances with
  `input_is_delta=False`.

Why not trigger on PnL alone? PnL is late and scale-dependent. ECE detects
"the model says 90% but wins 30%"; `rho_pn_sq` detects "losses arrive
together"; the EWI detects "the calibration integrity is accelerating
downward". Together they distinguish a bad regime from a broken model.

### 4.3 Design implemented

The full trigger table, thresholds, request format, and operator runbook live in
[docs/ONLINE_CALIBRATION.md](ONLINE_CALIBRATION.md). Summary:

`src/system1/monitoring/online_calibration.py`:

1. The loop feeds one `CalibrationObservation` per fully closed trade
   (realized return, PnL, stake, side, entry `probability_profitable`, entry
   `expected_return`).
2. The monitor keeps a rolling window (default 40 trades) and computes:
   rolling win rate, mean return, PnL, ECE, Brier score, long share, GRG
   `norm_alpha_s_sil`, `rho_pn_sq`, and the EWI reading.
3. It emits a `CalibrationStatus` with explicit reason codes:
   `CALIBRATION_ECE_DRIFT`, `WIN_RATE_DEGRADATION`, `NEGATIVE_EXPECTANCY`,
   `DIRECTIONAL_BIAS_DRIFT`, `GRG_EARLY_WARNING`, `GRG_COLLAPSE`.
4. When any reason fires it proposes concrete overrides (for example
   `directional_logit_bias: 0.0`, tighter `entry_conf_threshold_override`,
   lower `kelly_scale_max`, halved stake on collapse) and writes
   `data/calibration/recalibration_request.json`. It never silently mutates
   live physics. The current status is also stored in
   `system_config['calibration.online']` and exposed in the loop status JSON.
5. State is persisted to `data/calibration/online_calibration.json`, so a
   restart does not lose the learning window.

A request cooldown (default 1 hour) prevents log/disk spam. The monitor
degrades gracefully to deterministic ECE/win-rate checks if `grg` is not
importable.

### 4.4 What an operator does with a request

The request contains the reasons, sample size, evidence metrics, and proposed
overrides. Applying them is an explicit step (edit `config/physics.yaml` or
`config/default.yaml`, or use `s1 risk configure`), then restart/reload. That
keeps a human in the loop while the detection is automatic.

---

## 5. Fixes applied in this audit

| # | Issue | Fix | Files |
|---|---|---|---|
| 1 | Consecutive-loss deadlock | Streak is treated as stale after `max_consecutive_loss_cooldown_minutes` (default 240) with no new loss; configurable, 0 preserves legacy | `src/system1/risk/exposure.py`, `src/system1/risk/engine.py`, `src/system1/core/settings.py`, `config/default.yaml`, `src/system1/trading/loop.py` |
| 2 | Entry inference every 5 s | Track `_last_evaluated_candle`; evaluate each symbol at most once per closed bar. Operator lock/halt states re-check next poll | `src/system1/trading/loop.py` |
| 3 | Correlated same-bar cluster | `max_entries_per_bar` (default 3) caps opens per timeframe/bar before inference | `src/system1/trading/loop.py`, `src/system1/core/settings.py`, `config/default.yaml` |
| 4 | Position Head out of distribution | Artifact retrained with early checkpoints; `min_position_eval_minutes` lowered to 15 (one bar). SL/TP still own the pre-bar hold | `scripts/build_and_calibrate_s1.py`, `models/trader_s1_15m`, `src/system1/trading/loop.py`, config |
| 5 | Single OOD EXIT churns trades | `position_exit_confirmations` (default 2) requires consecutive bar-level EXITs | `src/system1/trading/loop.py`, config |
| 6 | Stale long prior | `directional_logit_bias` set to 0.0 in `config/physics.yaml` | `config/physics.yaml` |
| 7 | No drift detection | GRG-driven online calibration monitor + persistent recalibration requests | `src/system1/monitoring/`, `src/system1/trading/loop.py` |
| 8 | Empty equity telemetry | Persist an `EquitySnapshot` on every full close | `src/system1/trading/loop.py` |
| 9 | Training missed early holds | Calibration checkpoints now include the first 3 closed bars plus the legacy 35%/70% points | `scripts/build_and_calibrate_s1.py` |

Regression coverage: `tests/unit/test_deep_audit_fixes.py` (deadlock reset,
bar cadence, per-bar cap, trained-horizon gate, exit hysteresis, ECE/Brier,
GRG monitor reasons/proposals/persistence, bias removal). Existing tests were
updated only to disable the new horizon/confirmation gates where they
explicitly test the underlying bar or telemetry behaviour.

---

## 6. Remaining work (not silently fixed)

1. **Position Head retrained (done 2026-12-05).** The artifact now includes
   checkpoints on the first 3 closed bars plus the legacy 35%/70% points, and
   the serving horizon is lowered to 15 minutes. Validate it on a fresh paper
   run; the archived pre-retrain artifact remains at
   `data/archives/models/trader_s1_15m_pre_bias0_20261205/` and requires the
   60-minute guard if restored.
2. **Entry artifact rebuilt (done 2026-12-05).** The recalibration tuned gates
   with `directional_logit_bias: 0.0`. Runtime still applies the stricter
   `config/physics.yaml` overrides (0.40 / 0.25 / 0.001); align or intentionally
   keep them tighter after reviewing the holdout.
3. **Redesign portfolio concentration.** `max_entries_per_bar: 3` is a
   stop-gap. A same-direction exposure cap (e.g. max 50% of equity in one
   direction) or a correlation/cluster budget would be more principled.
4. **Prune decision history.** The 79 MB DB is dominated by duplicate rows.
   Add a retention policy (keep signals and state changes, sample
   `DO_NOTHING`) so decision logging does not grow without bound.
5. **Validate online calibration on replay.** Backtest the monitor against the
   57 live trades to confirm it would have requested recalibration before the
   2026-12-05 cluster, then tune `min_samples` / thresholds.

---

## 7. Reproduction commands

```bash
# Live result summary
sqlite3 data/system1.db "select count(*), sum(realized_profit), sum(fees) from trades where is_open=0;"

# Decision distribution and the risk block
sqlite3 data/system1.db "select action, count(*) from system1_decisions group by action;"
sqlite3 data/system1.db "select value from system_config where key='trading.loop';"

# New regression suite
.venv/bin/python -m pytest tests/unit/test_deep_audit_fixes.py -q

# Full gate
.venv/bin/python -m pytest -q
```
