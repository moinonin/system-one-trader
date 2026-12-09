# Production Deployment Checklist — System 1 Trader (`trader-s1`)

Use this checklist before promoting any model artifact or threshold change.
Every box must be checked and recorded. **Nothing is auto-promoted.**

Related:
- [Engineering spec](TRADER_ENG_SPEC.md)
- [Full application audit](reports/FULL_APPLICATION_AUDIT.md)
- [Sprints](SPRINTS.md)

---

## 1. Code & Test Gate

- [ ] `python -m pytest -q` passes with exit code `0`.
- [ ] No absolute user paths added to code, docs, or test scripts (repository-relative paths only).
- [ ] No secrets, credentials, or generated `outputs/` artifacts staged.
- [ ] `make config-validate` passes for the target profile.

## 2. Model & Threshold Gate

- [ ] Sweep re-run with the **current** calibration code:
      `make experiment-sweep` → `data/experiments/grg_dual_objective_sweep.json`.
- [ ] Sweep uses live parity: dominant direction, directional logit bias,
      first-principles expected return, and the real 15 bps round-trip cost.
- [ ] Candidate evaluated on **walk-forward pooled** out-of-sample trades
      (expanding folds over the last 45%), not only the single 70/15/15 split.
- [ ] Candidate clears fixed **production gates** (`0.40 / 0.25 / 0.001`), not
      only per-fold tuned gates.
- [ ] Acceptance criteria met:
      `>= 20` OOS trades, `PF >= 1.10`, `cum_return > 0`, position accuracy
      `>= 0.45`, position ECE `<= 0.35`.
- [ ] Gains are not concentrated in a single regime/fold without a written
      justification.

## 3. Calibration & Drift (TODO — required before scaling live capital)

> Current behaviour: `entry_prof_iso` and `entry_temp` are fitted once during
> `fit_entry`/`make calibrate` and pickled into the artifact. `prob_profitable`
> is recomputed per closed bar from market features, but the mapping and the
> `min_prob_profitable` gate are **static**. There is no online recalibration.

- [ ] **TODO:** Define a periodic recalibration schedule and trigger
      (e.g. every 30 days, every 250 new trades, or when calibration drift
      exceeds a threshold). Record owner and approval path.
- [ ] **TODO:** Implement a scheduled recalibration job that rebuilds the
      artifact from the latest corpus and produces a fresh sweep report, without
      touching the active artifact.
- [ ] **TODO:** Implement (or explicitly defer) an **online/rolling calibration
      loop** for `entry_prof_iso` — e.g. rolling OOF isotonic/Platt mapping over
      a trailing trade window, or periodic re-fit with a holdout gate.
- [ ] **TODO:** Add drift monitoring for calibration and gate health:
      - entry ECE / Brier score vs holdout baseline,
      - distribution of `prob_profitable` and the fraction passing each gate,
      - realised win rate vs predicted probability (reliability curve),
      - trade rate and abstention rate per timeframe.
- [ ] **TODO:** Wire drift alarms (log + operator notification) when:
      - `prob_profitable` range collapses below the configured gate again,
      - ECE exceeds the acceptance bound on a rolling window,
      - trade rate drops to zero or spikes above the validation rate.
- [ ] **TODO:** Document the rollback procedure: previous artifact version,
      registry record, and the exact command to re-activate it.
- [ ] Online calibration (if enabled) must **not** rewrite the deployed artifact
      in place; it must produce a candidate that passes Sections 2–4 before
      activation.

## 4. Artifact & Config Gate

- [ ] Rebuild candidate artifact into a **staging directory** first
      (`scripts/build_and_calibrate_s1.py --output-dir <staging>`), never directly
      over the live model.
- [ ] Candidate metadata recorded: model version, feature version, training
      period, corpus size, holdout metrics, sweep path.
- [ ] `config/physics.yaml` entry overrides are `null` (artifact manifest
      gates govern) or, if deliberately pinned for this candidate, match the
      reviewed candidate's manifest.
- [ ] `config/default.yaml` `system1.confidence_threshold` and
      `risk.min_confidence` are consistent with the candidate's manifest
      `entry_conf_threshold` — a stale higher value vetoes every signal the
      new head can emit (2026-12-07..08 outage).
- [ ] Model registry version bumped; old artifact retained for rollback.

## 5. Paper Trading Gate

- [ ] `make infer` offline smoke check passes.
- [ ] `make clean-db` (after `make archive-db`) and fresh schema/artifact
      activation verified empty.
- [ ] `make trade-start` paper run for a documented window:
      - no same-candle churn,
      - decision rows written,
      - no inference timeout errors,
      - realised PnL, win rate, and trade count comparable to the sweep's OOS
        rate.
- [ ] `make pnl` / `make trade-list` reconcile with the paper account.

## 6. Live Authorization Gate

- [ ] Paper results reviewed against the sweep acceptance criteria.
- [ ] Kill switch verified end-to-end (`s1 risk halt` stops new entries in the
      running loop, not just the CLI process).
- [ ] Daily-loss, drawdown, exposure, and consecutive-loss limits verified with
      forced test conditions.
- [ ] Exchange testnet smoke run passes; mainnet public feed verified against
      the Bybit UI.
- [ ] Operator sign-off recorded with date, artifact version, thresholds, and
      sweep report path.

## 7. Post-Deployment Monitoring

- [ ] First 24h: compare live trade rate, WR, PF, and abstention rate to the
      paper window and sweep expectation.
- [ ] First 7d: review calibration drift signals from Section 3.
- [ ] Any material deviation triggers rollback per Section 3.

---

## Current Status Snapshot (2026-12-03)

- Production artifact `models/trader_s1_15m` was **not** replaced by the latest
  sweep. `make calibrate` is required to build the refit candidate.
- `config/physics.yaml`: `conf_threshold_override=0.40`,
  `min_prob_profitable_override=0.25`, `min_expected_return_override=0.001`.
- Latest walk-forward pooled results at production gates:
  - **15m:** 27 trades, 70.4% WR, +25.93%, PF 2.72, max DD 7.47%.
  - **5m:** 26 trades, 46.2% WR, +6.08%, PF 1.54, max DD 4.17%.
  - **1m:** 9 trades, +0.81%, PF 1.13 (fails minimum sample).
  - **3m:** 15 trades, −4.90%, PF 0.70 (reject).
- Caveat: 15m gains are concentrated in two of four folds; treat as a
  candidate, not a proven live edge. See
  `data/experiments/grg_dual_objective_sweep.json`.
