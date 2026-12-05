# Online Calibration — Triggers & Operator Runbook

Status: implemented 2026-12-05.
Code: `src/system1/monitoring/online_calibration.py`.
Integration: `src/system1/trading/loop.py` (`_record_calibration_observation`).

This document describes **what triggers recalibration**, what the system does
automatically, and what an operator must do.

---

## 1. Two different events

| Event | Automatic? | Result |
|---|---|---|
| **Recalibration request** | Yes | Writes `data/calibration/recalibration_request.json` with reasons + proposed overrides |
| **Actual calibration** | No | Operator runs the build script, reviews the artifact, restarts the loop |

The monitor never mutates `config/physics.yaml`, `config/default.yaml`, or the
deployed artifact on its own.

---

## 2. What feeds the monitor

The loop sends one `CalibrationObservation` per **fully closed trade**:

- realized return and net PnL
- stake and side (long/short)
- the entry decision's `probability_profitable`
- the entry decision's `expected_return`

Predictions are looked up from the decision that opened the trade. If the
decision row is missing (legacy trade), the observation still contributes to
PnL/GRG metrics but not to prediction-based ECE.

---

## 3. When a request fires

A request fires when **at least 12 closed trades** are in the rolling window
and **any one** of these is true:

| Reason code | Condition | Default threshold |
|---|---|---|
| `CALIBRATION_ECE_DRIFT` | Expected calibration error of entry `probability_profitable` vs realized wins | `ECE > 0.12` |
| `WIN_RATE_DEGRADATION` | Rolling win rate | `< 0.35` |
| `NEGATIVE_EXPECTANCY` | Rolling mean realized return | `< 0` |
| `DIRECTIONAL_BIAS_DRIFT` | Share of long trades | `>= 0.75` |
| `GRG_EARLY_WARNING` | `grg.EarlyWarningSystem.warning` | `True` |
| `GRG_COLLAPSE` | `grg.EarlyWarningSystem.collapse` | `True` |

Evaluation runs **once per full close**. Requests are rate-limited to **one per
hour** (`request_cooldown_s = 3600`).

### 3.1 GRG early warning

The monitor computes, on the same rolling window:

- `grg.calculate_moment_sgo_metrics(...)` → `norm_alpha_s_sil`, `rho_pn_sq`
- a scale-free calibration-integrity stream:
  `alpha_t = clamp(1 − ECE_t − rho_pn_sq_t, 0, 1)`
- `grg.EarlyWarningSystem` over that stream (`threshold = 1.0`,
  `safety_floor = 0.1`, `alpha_ema = 0.3`, `mu = 3 * nu`)

The EWS flags `warning` / `collapse` when calibration integrity loses velocity
and momentum, before raw PnL fully breaks.

### 3.2 Defaults

Constructor defaults in `OnlineCalibrationMonitor`:

```text
window_size              = 40 trades
min_samples              = 12
ece_drift_threshold      = 0.12
rate_drift_threshold     = 0.35
long_bias_threshold      = 0.75
grg_window               = 20
ewi_threshold            = 1.0
request_cooldown_s       = 3600
```

These are code defaults; they are not yet exposed in YAML.

---

## 4. What the request contains

Written to `data/calibration/recalibration_request.json`:

```json
{
  "generated_at_ms": 1760000000000,
  "status": {
    "n_observations": 40,
    "rolling_win_rate": 0.32,
    "rolling_mean_return": -0.004,
    "rolling_pnl": -160.0,
    "expected_calibration_error": 0.18,
    "brier_score": 0.31,
    "long_share": 0.82,
    "grg_norm_alpha_s_sil": 0.42,
    "grg_rho_pn_sq": 0.71,
    "calibration_alpha": 0.11,
    "ewi": 1.4,
    "warning": true,
    "collapse": false,
    "recalibration_required": true,
    "reasons": ["CALIBRATION_ECE_DRIFT", "DIRECTIONAL_BIAS_DRIFT"],
    "proposals": {
      "directional_logit_bias": 0.0,
      "entry_conf_threshold_override": 0.45,
      "entry_min_prob_profitable_override": 0.35
    }
  }
}
```

Proposal rules:

| Trigger group | Proposed override |
|---|---|
| Directional bias drift | `directional_logit_bias: 0.0` |
| ECE drift / GRG warning / GRG collapse | `entry_conf_threshold_override: 0.45`, `entry_min_prob_profitable_override: 0.35` |
| Negative expectancy / win-rate degradation / GRG collapse | `kelly_scale_max: 0.75` |
| GRG collapse | `stake_multiplier: 0.5` |

Proposals are starting points, not automatically applied values.

---

## 5. Where status is visible

- Loop status JSON (`s1 trade status`, `make trade-status`):
  `calibration` object with the latest `CalibrationStatus`.
- Database: `system_config['calibration.online']`.
- Persistent monitor state:
  `data/calibration/online_calibration.json` (rolling observations + last
  request time; survives restart).
- Logs: `online_calibration_recalibration_requested` (warning level) with
  reasons and proposals.

All three runtime files live under `data/calibration/`, which is gitignored.

---

## 6. Operator procedure when a request fires

1. Read `data/calibration/recalibration_request.json`.
2. Check the reasons and sample size. Do not act on fewer than 12 trades.
3. Review the proposed overrides. Apply the safe ones first:
   - `config/physics.yaml` is hot-reloaded.
   - `config/default.yaml` needs a loop restart.
4. If the model itself is drifting (persistent ECE / GRG collapse), rebuild:

   ```bash
   .venv/bin/python -u scripts/build_and_calibrate_s1.py \
     --timeframe 15 --corpus binance,rotich
   ```

5. Compare the new `models/trader_s1_15m/manifest.json` against the previous
   metrics (see `docs/MODEL_PROVENANCE.md`).
6. Run `pytest -q`.
7. Restart the loop so the new artifact is loaded.

If you restore an archived artifact, also restore its serving guards (for
example, the pre-2026-12-05 artifact requires
`min_position_eval_minutes: 60`).

---

## 7. What this does not do

- It does not retrain automatically.
- It does not edit YAML or the artifact.
- It does not halt trading on its own (`GRG_COLLAPSE` only proposes a stake
  multiplier).
- It does not replace the risk engine's kill switch or consecutive-loss
  cool-down.

For the audit evidence that motivated this monitor, see
`docs/DEEP_AUDIT.md` §4.
