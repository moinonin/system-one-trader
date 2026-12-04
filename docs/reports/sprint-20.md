# Sprint 20 — Backtesting Replay & Reconciliation (Forecast Engine)

**Status:** Shipped 2026-12-03. Spec: [`docs/SPRINTS.md`](../SPRINTS.md) Sprint 20, [`docs/reporting.md`](../reporting.md) N/A.
**Philosophy:** the engine is developed backwards — it must first regenerate the
trader's own recorded net PnL to the cent (Tier A), then earn the right to
forecast (Tier B).

## Files

| Change | Files |
| --- | --- |
| Shared accounting module (new) | `src/system1/execution/accounting.py` — `slipped_fill_price`, `fill_fee`, `trade_net` |
| Loop/bridges refactored onto it | `trading/loop.py` (entry, close, increase paths), `execution/paper_broker.py`, `backtesting/simulator.py`, `backtesting/engine.py` (close path) |
| Ledger adapters (new) | `src/system1/backtesting/ledgers.py` — `RecordedTrade`, `System1LedgerAdapter`, `FreqtradeLedgerAdapter` (read-only SQLite URIs, schema-tolerant via `SELECT *` + `Row`) |
| Replay engine (new) | `src/system1/backtesting/replay.py` — `ReplayEngine`, `ReconciliationReport` |
| Tier B engine extensions | `backtesting/engine.py` — `run_portfolio` (interleaved multi-symbol, shared balance), per-symbol SL/TP isolation, per-symbol equity marks, per-bar funding (`BacktestConfig.funding_rate`), symbol-parameterized risk state |
| Forecast (new) | `services/backtest_service.py::forecast` (bootstrap CI, cost breakdown, caveat, markdown report) |
| CLI | `cli/backtest.py` — `s1 backtest reconcile`, `s1 backtest forecast` (Sprint 19 renderer, `--format table\|json\|csv`, exit 1 on reconciliation FAIL) |
| Spec | `TRADER_ENG_SPEC.md` §9.5.1 (replay + forecast contract) |

## Tier A evidence — reconciliation runs (2026-12-03)

`s1 backtest reconcile` identity: `replayed_net = (exit − entry) × qty × direction − fees + funding`
with funding signed position-perspective (empirically verified: Freqtrade
`close_profit_abs` includes `funding_fees` with that sign).

| Ledger | Trades | Result | Recorded net | Replayed net | Max abs delta | Realized fee bps vs model |
| --- | --- | --- | --- | --- | --- | --- |
| `data/system1.db` (our live paper ledger) | 19 closed | **PASS** (exit 0) | +86.9589 | +86.9589 | 0.0000 | 5.50 vs 5.50 |
| `docs/tradesv3rotichUSDT10.sqlite` (Freqtrade) | 302 closed | **FAIL — 1 ledger anomaly** | +7,301.50 | +7,083.19 | 218.3188 | 2.28 vs 5.50 |
| `docs/tradesv3binance.sqlite` (Freqtrade) | 723 closed | **PASS** (exit 0) | +3,875.45 | +3,875.45 | ~5e-9 | 2.18 vs 5.50 |

Findings:

1. Our own ledger reconciles **to the cent** — the accounting refactor is
   behaviour-identical (123 → 133 tests green through the change; the running
   trader picks it up on restart).
2. The rotich ledger's single failure (`CFX/USDT:USDT`, trade 248: recorded
   +438.10 vs replayed +219.78) is a **source-ledger bookkeeping anomaly** —
   its `orders` table shows two full-amount exit fills (2.07× entry notional)
   while the recorded net reflects a single exit. Exactly the class of issue
   reconciliation exists to surface; not absorbed, not hidden.
3. Cost-model calibration from foreign ledgers: realized ~2.2–2.3 bps (maker
   fee reality) vs our 5.5 bps taker assumption — the forecast tier can now
   use measured costs.

## Tier B evidence

- `tests/backtesting/test_forecast.py` (deterministic `FakeModel`, static
  candle service): portfolio replay across two symbols with one shared
  balance; per-symbol SL/TP isolation (a position is never stopped out by a
  foreign symbol's candle); shared-balance invariant
  `balance = initial + Σ net − funding` holds to 1e-6 with all positions
  force-closed; funding charges reduce longs and the metrics report it.
- `s1 backtest forecast` renders the Sprint 19 table with a summary line
  carrying net PnL, bootstrap 90% CI, and the in-sample caveat; `--report`
  writes the markdown version. Real-window runs require `s1 data download`
  coverage first (candle store is empty until downloaded).

## Tests

- New: `tests/backtesting/test_accounting.py` (6), `test_ledgers.py` (3),
  `test_replay.py` (6), `test_forecast.py` (4), `tests/cli/test_backtest_reconcile.py` (6) = 25.
- Full suite: **133 passed** (was 108 pre-sprint).

## Decisions & limitations

- Adapters never read `max_rate`/`min_rate` (point-in-time rule; REBUTTAL.md).
- Tier A uses **recorded** fees in the identity — foreign fee conventions
  cannot create artificial deltas; their cost rate is reported separately.
- Funding sign convention documented on `RecordedTrade.funding_fees`
  (position perspective, included in recorded net).
- Forecast is explicitly in-sample; bootstrap CI is over replayed trade PnLs,
  not a held-out guarantee (spec §9.5.1).
- Tier B exits are SL/TP + entry-signal churn only — the Position Head
  (HOLD/EXIT/REDUCE/INCREASE parity) is not yet wired into the backtest
  engine; noted as follow-up work.

## Remaining

- Wire `PositionDecision` handling into `BacktestEngine` (position-head parity).
- Real-window forecast runs after `s1 data download` for the configured universe.
- Optional: emit `cost_model.json` from reconcile for Tier B consumption
  (currently reported in-payload).
- **Resolved during the sprint:** the Tier B candle "mystery" was
  `build_store` selecting the **ParquetCandleStore** (`settings.market_data.storage`),
  not the sqlite store — synthetic test candles landed under
  `data/market/<exchange>/<symbol>/` and persisted across runs, which made the
  sqlite-backed probe misleading. Tier B unit tests now use a hermetic
  `StaticCandleService`; the leaked synthetic parquet dirs were deleted, and
  `data/market/` + Freqtrade WAL sidecars were gitignored.
