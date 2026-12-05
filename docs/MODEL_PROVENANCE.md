# Model Provenance & Directional-Bias Note

Last updated: 2026-12-05

## Directional bias removed

`config/physics.yaml`:

```yaml
entry:
  directional_logit_bias: 0.0   # was 0.563
```

What it was: a **post-training logit adjustment**, not a learned weight. At
inference it added `+0.2815` to `GO_LONG` and `−0.2815` to `GO_SHORT`.

Why it existed: it was fitted to the Oct–Nov 2026 calibration corpus, whose
labels were imbalanced (64 long vs 167 short hard labels). That is a
bear-market prior fitted on one regime.

Why it was removed: live results (2026-12-03 → 2026-12-05) showed it was
harmful, not neutral:

- 1,016 `GO_LONG` signals vs 19 `GO_SHORT` signals.
- Long trades: 38 trades, 12 wins, **−210.47** net.
- Short trades: 19 trades, 12 wins, **+26.64** net.
- It suppressed working shorts and amplified the correlated long cluster that
  lost most of the drawdown.

Full evidence: `docs/DEEP_AUDIT.md`.

Reverting: set `entry.directional_logit_bias` back to `0.563` in
`config/physics.yaml`. This is a runtime override (the model reloads the YAML
when it changes), so no artifact rebuild is needed to change it. Do not set it
back without a fresh regime-specific study.

## Artifact backup (pre-recalibration)

The deployed 15m artifact was backed up before the 2026-12-05 recalibration:

```
data/archives/models/trader_s1_15m_pre_bias0_20261205/
```

Contents: `artifact.pkl` + `manifest.json`.

- SHA-256 of `artifact.pkl`:
  `52f27c7ef774714d568e2aa5f2cc87f4d56d6baa7abfcfba831116294b8c3e67`
- Original manifest: entry gates `0.40 / 0.35 / 0.001`, `entry_temp 0.75`,
  `pos_temp 1.1`, entry ECE 0.0525, position ECE 0.0428, 945 entry rows,
  1430 position rows.
- Known limitation: position checkpoints only at 35%/70% of each trade
  (`elapsed_minutes` mean 733), which caused the 57/57 `EXIT` live behaviour.

Restore with:

```bash
cp -a data/archives/models/trader_s1_15m_pre_bias0_20261205/. models/trader_s1_15m/
```

## 2026-12-05 recalibration

Command:

```bash
.venv/bin/python -u scripts/build_and_calibrate_s1.py \
  --timeframe 15 --corpus binance,rotich
```

Completed successfully (19.78 s, teacher cache `jev-1.14.0`). Artifact path:
`models/trader_s1_15m`. New SHA-256 of `artifact.pkl`:
`191d989d7674bc843f0049f2b3cef6f9b5a04630e39d5bc0458415e790b2ed30`.

Changes in this run vs the archived artifact:

- `directional_logit_bias` is `0.0` during gate tuning.
- Position checkpoints now include the first 3 closed bars plus the legacy
  35% / 70% points: 880 entry rows, **3,942** position rows (was 1,430).
- Same corpus (Binance Strategy312rl + Rotich Strategy311rl, 15m).

| Metric | Archived (pre) | Rebuilt (2026-12-05) |
|---|---|---|
| Entry temperature | 0.75 | 1.65 |
| Entry ECE (post-cal) | 0.0525 | **0.0422** |
| Entry tuned gates | 0.40 / 0.35 / 0.001 | 0.30 / 0.15 / −0.002 |
| Entry holdout accuracy | 0.7958 | 0.6667 |
| Position temperature | 1.1 | 0.9 |
| Position ECE (post-cal) | 0.0428 | **0.0374** |
| Position holdout accuracy | 0.7395 | **0.8209** |
| Position holdout ECE | 0.0662 | 0.1010 |
| Position rows | 1,430 | **3,942** |
| Holdout S1 trades taken | 7 | 79 |
| Holdout S1 win rate | 0.7143 | 0.4557 |
| Holdout S1 realised cum return | — | +26.91% |
| Holdout S1 realised profit factor | — | 1.393 |

Notes:

- Runtime still applies the stricter `config/physics.yaml` overrides
  (`entry_conf_threshold_override: 0.40`,
  `entry_min_prob_profitable_override: 0.25`,
  `entry_min_expected_return_override: 0.001`), not the looser tuned gates
  above. That is a deliberate risk choice; review the holdout before matching
  the artifact exactly.
- `min_position_eval_minutes` is lowered from 60 to 15 because the retrained
  head now has in-distribution checkpoints from the first closed bar.
- If you restore the archived artifact, also raise
  `min_position_eval_minutes` back to 60.

