# trader-s1 replication exercise — 2026-12-04

Goal: prove the import → calibration pipeline is trustworthy by rebuilding a
twin of the shipped `trader_s1_15m` (the active `trader-s1`) from its own
source data, then backtesting original vs twin on an identical window.

## What the shipped model is

`make calibrate` = `scripts/build_and_calibrate_s1.py --timeframe 15`, corpus
`binance,rotich` (the two 1m dry-run ledgers, 800 closed trades), WITH the
Jev teacher (labels cached in the tracked
`data/distill/jev_cache_strategy312rl_strategy311rl_15m.json`), live physics
(`directional_logit_bias: 0.563`). Built 2026-12-02 at commit `9c8acc3`;
`trader_s1/` is byte-identical since then.

## Twins built

| artifact | script | OHLCV cache | entry rows | jev labels | conf/min_pp | entry_temp |
| --- | --- | --- | --- | --- | --- | --- |
| `trader_s1_15m` (original) | 9c8acc3 | Dec-2 cache (LOST) | 945 | 311 | 0.40 / 0.35 | 0.75 |
| `trader_s1_15m_twinA` | 9c8acc3 | surviving Dec-3 cache (800/800) | 880 | 180 | 0.30 / 0.15 | 1.65 |
| `trader_s1_15m_twinA2` | 9c8acc3 | fresh fetch, original (lossy) code | 878 | 180 | 0.30 / 0.15 | 1.60 |
| `trader_s1_15m_twinB` | current | surviving Dec-3 cache | 880 | 180 | 0.30 / 0.15 | 1.65 |

## Findings

1. **The pipeline is deterministic.** TwinA ≡ TwinB: identical entry-probability
   vectors (max |ΔP| = 0.0000 to 4 dp, mean |ΔP| identical), identical
   thresholds/temps/metrics. The `trader_s1/` package (features + model) is
   unchanged since the original build. TwinA2 (fresh fetch, original lossy
   fetcher) lands within 2 rows / ~0.01 acc of TwinA — the old single-request
   fetcher's stochastic window losses are the only residual variance.
2. **Bitwise replication of the ORIGINAL is impossible.** Its exact training
   inputs no longer exist: the Dec-2 OHLCV cache was overwritten in place on
   Dec 3 (gitignored → not in history; no APFS/TM snapshots), and the
   teacher-label overlap is row-set-dependent (the committed jev cache matches
   311 ids of the original 945-row set, only 180 of any rebuild's ~880-row
   set, because flat-row admission depends on window contents). No rebuild
   path reproduces 945 rows / conf 0.40 / temp 0.75.
3. **Behavioral delta, measured** (`s1 backtest run`, ETH/USDC:USDC 15m,
   2026-11-04 → 2026-12-04, identical candles/costs — raw outputs in
   `bt_original.json` / `bt_twinB.json`):
   - original: 58 trades (42 W), net +274.73, PF 4.29, avg hold 238.9 bars
   - twinB: 7 trades (0 W), net −15.69, avg hold 14.6 bars
   - prediction probe (880 rows, gate under live physics): argmax agreement
     80.5%, mean |ΔP| 0.145; gates both pass 81, original-only 34, twin-only
     273 (the twin's val-tuned thresholds are looser).
   The twin is a functioning model, not a clone. n=7 for the twin is thin,
   but the direction is unambiguous.

## Lessons / actions

- RESOLVED 2026-12-04: every calibration now records `metadata.provenance`
  in the manifest — per-ledger/OHLCV-cache/jev-cache/physics sha256s,
  dataset row checksums (entry + position), label mode and barriers, git
  sha (±dirty), python/numpy/sklearn versions, round-trip fee. Verified:
  recorded hashes match independent `shasum`, and two identical runs
  produce identical provenance (backtest313c, 8399/15342 rows). All
  artifacts in this study predate the fix and carry no provenance block —
  every calibration from now on is auditable.
- The current pipeline (paginated fetch, merge-cache, fixed seeds) is the
  deterministic reference going forward; treat rebuilt artifacts as new
  models, not restorations.
- `s1 backtest run --model <name>:<version>` resolves through the model
  registry; `sync()` registers `models/trader_s1_*/` dirs under dir-name
  versions and cannot hijack the active record (verified before/after).
  Note the engine hardcodes `exchange=bybit` — downloads for backtests must
  use `--exchange bybit`.

## Reproduce

```bash
# Twin with the pinned original recipe (original script, current caches)
PYTHONPATH=src:. .venv/bin/python \
  rosolver_study/trader_s1_replication/build_twin_9c8acc3.py \
  --timeframe 15 --corpus binance,rotich \
  --output-dir models/trader_s1_15m_twinA

# Twin with the current pipeline
PYTHONPATH=src:. .venv/bin/python scripts/build_and_calibrate_s1.py \
  --timeframe 15 --corpus binance,rotich --no-teacher \
  --output-dir models/trader_s1_15m_twinB

# Backtest both (needs the registry sync + bybit candle coverage)
PYTHONPATH=src:. .venv/bin/s1 backtest run --model trader-s1:1.0.0 \
  --symbol "ETH/USDC:USDC" --timeframe 15m \
  --start 2026-11-04 --end 2026-12-04
PYTHONPATH=src:. .venv/bin/s1 backtest run \
  --model trader-s1:trader_s1_15m_twinB --symbol "ETH/USDC:USDC" \
  --timeframe 15m --start 2026-11-04 --end 2026-12-04
```
