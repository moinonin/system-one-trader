# System 1 Trading Platform — Sprint Guide

**Source of truth:** [`docs/TRADER_ENG_SPEC.md`](TRADER_ENG_SPEC.md)
**Status:** Active development guide. This file is the contract between the spec and the code.
**Last updated:** 2026-12-03
**Progress:** Sprints 1–13 complete — see [`docs/reports/sprint-01.md`](reports/sprint-01.md), [`docs/reports/sprint-02-to-06.md`](reports/sprint-02-to-06.md), and [`docs/reports/sprint-13.md`](reports/sprint-13.md). Next: Sprint 14 (REST API + frontend). The **Generalization track (Sprints 15–18)** below turns the platform into a clone-and-configure product: onboarding/preflight for newcomers, and a pluggable feature-schema + teacher-distillation pipeline for advanced users who bring their own calibration data and a TypeSafe Jev API key.

---

## 0. How to use this guide

This document turns the engineering spec into an executable sequence of sprints. Every sprint:

- has a **single purpose** and a **binary definition of done**;
- ships **CLI-visible behaviour**, never library-only work;
- lists **files to create/modify** before any code is written;
- ends with a **phase report** (files, decisions, functionality, tests, limitations, remaining tasks) as required by spec §22.

**Rules that apply to every sprint:**

1. One sprint at a time. Do not start Sprint N+1 before Sprint N's report is filed.
2. No business logic in CLI command handlers (spec §2.2, §22.9).
3. No component depends on `typer`, `rich`, or any CLI import (spec §2.2).
4. System 1 owns decisions. The execution engine owns order execution and exchange-state reconciliation (spec §1, §2.1).
5. Exchange-specific logic lives behind the adapter interface only (spec §2.4).
6. Every prediction is validated before it can reach the order submission layer (spec §4.3).
7. Dry-run/paper is the default. Live mode requires explicit authorization (spec §5).
8. Tests land in the same sprint as the code they cover (spec §22.10).
9. No placeholder that "appears operational". If a capability is unimplemented, it errors explicitly (spec §22.17).
10. The frontend is **not** part of any sprint except Sprint 14 (last).

**Definition of Done (per sprint):**

```
- [ ] All listed commands exist and respond correctly (no tracebacks)
- [ ] `pytest` green, including new tests for the sprint's behaviour
- [ ] `s1 <group> --help` renders and matches this guide's command table
- [ ] No CLI import reachable from core/domain packages
- [ ] Phase report written to docs/reports/sprint-NN.md
```

---

## 1. Current state of the repository

Before sprint planning, note what already exists. **Do not rebuild it.**

| Path | Status | Notes |
| --- | --- | --- |
| `trader_s1/contracts.py` | Exists, spec-compliant | `EntryDecision` / `PositionDecision`, validators for spec §4.3. Reuse as the System 1 output contract. |
| `trader_s1/features.py` | Exists, spec-compliant | Point-in-time, zero-leakage feature pipeline; `filter_closed_bars`, `resample_ohlcv`. Reuse as the feature pipeline core. |
| `trader_s1/model.py` | Exists, calibrated | `SystemOneTraderModel` dual-head entry + position model, CPU-native, <5 ms inference. **This is System 1.** |
| `trader_s1/physics.py` | Exists, verified | First-principles excursion bounds + fractional Kelly stake sizing (Rosolver-verified). Used by risk sizing. |
| `trader_s1/jev_teacher.py` | Exists | Optional distillation teacher client. Training-only; not used at inference time. |
| `models/trader_s1_15m` | Exists, calibrated | 945 entry rows / 1430 position rows; holdout entry acc 0.796, entry ECE 0.098, position ECE 0.066. **Recommended default artifact.** |
| `models/trader_s1_1m`, `models/trader_s1_v1` | Exists | Secondary artifacts. |
| `scripts/build_and_calibrate_s1.py` | Exists | Training pipeline. Fold into `s1 model train` in Sprint 7. |
| `scripts/infer_demo.py` | Exists | Demo inference. Replace by `s1 trade decisions` / `s1 model evaluate`. |
| `docs/tradesv3binance.sqlite` | Exists | Freqtrade-format corpus. Read **through an adapter only** (spec §21 implementation note 3). |
| `rosolver_study/` | Exists | First-principles calibration evidence. Reference only. |
| `src/system1/` | **Does not exist** | Created in Sprint 1. All new platform code goes here. |
| `pyproject.toml` | **Does not exist** | Created in Sprint 1. |
| `tests/` | Exists (1 file) | `tests/test_trader_s1.py`. Keep green; expand per sprint. |

**Architectural stance on the existing `trader_s1` package:**

`trader_s1` is the *model implementation*. The platform must be able to swap it for LightGBM, XGBoost, a neural net, or an RL policy without touching the execution engine (spec §2.1). Therefore:

- `trader_s1` stays a **self-contained, dependency-light package** (numpy + scikit-learn only).
- The platform defines a `System1Model` **protocol/ABC** in `src/system1/models/base.py`.
- `src/system1/models/trader_s1_adapter.py` adapts `SystemOneTraderModel` to that protocol.
- The platform never imports `trader_s1` from outside `src/system1/models/` and `scripts/`.

---

## 2. Target architecture

```
                         SYSTEM 1 TRADING PLATFORM
                                   |
              +--------------------+--------------------+
              |                                         |
         CLI INTERFACE (s1)                     Future REST API
              |                                         |
              +--------------------+--------------------+
                                   |
                            APPLICATION CORE
                                   |
           +-----------------------+-----------------------+
           |                       |                       |
      Market Data             System 1               Execution
       Service                 Engine                Service
           |                       |                       |
      WS + CCXT REST        Feature Store          Risk Engine
           |              Model Registry           Order Manager
           +-----------------------+-----------------------+
                                   |
                          PERSISTENCE LAYER
                    (SQLAlchemy + Alembic, SQLite → Postgres)
```

Package layout (created progressively across sprints):

```
src/system1/
|-- cli/            # typer app + one module per command group
|-- core/           # events, enums, types, exceptions, settings, logging
|-- exchange/       # base.py (adapter ABC), bybit.py, hyperliquid.py, factory.py, websocket.py, ccxt_client.py, reconciler.py
|-- market_data/    # downloader.py, streams.py, candles.py, resampling.py, storage.py
|-- features/       # builder.py, schema.py, validation.py, historical.py
|-- models/         # base.py (protocol), system1.py, inference.py, registry.py, artifacts.py, trader_s1_adapter.py
|-- risk/           # engine.py, limits.py, exposure.py, kill_switch.py
|-- execution/      # engine.py, order_manager.py, position_manager.py, order_validator.py, fills.py
|-- backtesting/    # engine.py, broker.py, simulator.py, metrics.py, validation.py
|-- persistence/    # database.py, models.py, repositories/, migrations/
|-- analytics/      # performance.py, reporting.py, equity.py
|-- api/            # SPRINT 14 ONLY
`-- services/       # application services shared by CLI and (future) API
```

**Shared-service rule (spec §1, §13):** the CLI is an *interface* to the platform, never the location of logic. Every CLI command resolves an application service from `src/system1/services/` and calls it. The future API calls the same service objects.

---

## 3. Sprint sequence

The spec's eight phases (§21) are expanded into **14 sprints**. The frontend is deliberately pushed to the final sprint.

| # | Sprint | Spec phase | Depends on |
| --- | --- | --- | --- |
| 1 | Package scaffold, config, core primitives | §21 Phase 1 | — |
| 2 | Persistence layer, schema, migrations | §21 Phase 1 | 1 |
| 3 | Exchange adapter interface + Bybit REST (CCXT) | §21 Phase 1 | 1, 2 |
| 4 | Bybit WebSocket streaming + event bus | §21 Phase 1 | 3 |
| 5 | Market data: download, storage, resampling, validation | §21 Phase 2 | 2, 3 |
| 6 | Features + System 1 model interface + inference service | §21 Phase 3 | 1, 5 |
| 7 | Model training, registry, activation | §21 Phase 3 | 6 |
| 8 | Risk engine + kill switch | §21 Phase 4 | 2, 6 |
| 9 | Order manager, persistence, exchange submission | §21 Phase 4 | 3, 8 |
| 10 | Position manager + exchange reconciliation | §21 Phase 4 | 9 |
| 11 | Backtesting engine + metrics + reports | §21 Phase 5 | 6, 9 |
| 12 | Paper trading loop | §21 Phase 6 | 4, 10, 11 |
| 13 | Live trading enablement + operational hardening | §21 Phase 7 | 12 |
| 14 | REST API + frontend | §21 Phase 8 | 13 |
| 15 | Onboarding, preflight, and configuration truth (generalization) | new | 12 |
| 16 | Model provenance, cold start, and self-calibration (generalization) | new | 15 |
| 17 | Pluggable feature schemas + teacher distillation (generalization, advanced) | new | 16 |
| 18 | Distributed-user operational hardening (generalization) | new | 12 |
| 19 | Reporting & observability: unified CLI output rendering | [docs/reporting.md](reporting.md) | 12 |
| 20 | Backtesting replay & reconciliation (forecast engine, built backwards from the live ledger) | new | 19 |

Sprints 15, 16, and 18 are independent of Sprint 14 (no API dependency) and may run before it. Sprint 17 depends on 16. Sprint 19 (reporting) is also independent and shipped alongside 15–18. **Sprint 20 is next in execution order, ahead of Sprint 14**; it depends on 19 (uses the output renderer) and shares no dependency with 14–18.

**Critical path:** 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13 → 14.

**Parallelisable work:** Sprints 5 and 7 have independent sub-tasks (storage format vs. training pipeline). Sprint 11's metrics module can be built against recorded fixtures while Sprint 9 finishes.

---

## Sprint 1 — Package scaffold, configuration, core primitives

**Goal:** a working `s1` command, typed configuration with environment overrides, event types, and a logger. Nothing else.

### Deliverables

- `pyproject.toml` — package `system1`, console script `s1 = system1.cli.app:main`, Python `>=3.11` (current venv is 3.11.13; spec says 3.12+ — use `>=3.11` so the existing venv works, note as deviation).
- Dependency set: `typer`, `rich`, `pydantic`, `pydantic-settings`, `pyyaml`, `structlog`, `sqlalchemy`, `alembic`, `ccxt`, `pybit`, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `httpx`, `pytest`, `pytest-asyncio`.
- `src/system1/__init__.py`, `src/system1/main.py`
- `src/system1/core/` — `enums.py` (all spec enums), `types.py` (symbol/timeframe/decimal aliases), `exceptions.py` (hierarchy: `System1Error` → `ConfigurationError`, `ExchangeError`, `DataError`, `ModelError`, `RiskError`, `ExecutionError`, `PersistenceError`), `events.py` (event dataclasses + `EventBus`), `settings.py` (Pydantic settings), `logging.py` (structlog config, JSON + pretty modes).
- `src/system1/cli/app.py` — root Typer app, global `--config`, `--log-level`, `--json` options, `--version`.
- `config/default.yaml`, `config/development.yaml`, `config/production.yaml` — mirroring spec §15.
- `src/system1/services/` — empty package + `container.py` (dependency-injection container, spec §22.7).

### CLI surface

```
s1 --version
s1 config show
s1 config validate
```

### Acceptance criteria

- `s1 --help` renders a root command table listing all planned groups.
- `s1 config show` prints resolved configuration with secrets redacted (`***`).
- `s1 config validate` exits non-zero on invalid config and explains exactly which key failed.
- Environment overrides work: `SYSTEM1_TRADING_MODE=live s1 config show` reflects the override.
- `system1.core` imports no CLI/UI library.
- `pytest` green.

### Notes / constraints

- `trading.mode` default must be `paper`. `live` requires `live_authorized: false` until Sprint 13.
- Never log or print API keys, even redacted partially — print only presence.

---

## Sprint 2 — Persistence layer

**Goal:** a real database with the full spec §11 schema, migrations, and repositories. No trading logic yet.

### Deliverables

- `src/system1/persistence/database.py` — engine, session factory, SQLite/Postgres URL handling, `check_same_thread=False` for SQLite, WAL mode.
- `src/system1/persistence/models.py` — SQLAlchemy ORM for every table in spec §11.1: `exchanges`, `markets`, `candles`, `trades`, `orders`, `trade_events`, `order_events`, `system1_decisions`, `model_registry`, `pairlocks`, `trade_custom_data`, `system_config`, `backtest_runs`, `equity_snapshots`.
- `src/system1/persistence/migrations/` — Alembic environment + initial revision.
- `src/system1/persistence/repositories/` — one repository per aggregate: `trade_repository.py`, `order_repository.py`, `decision_repository.py`, `model_repository.py`, `market_repository.py`, `candle_repository.py`, `config_repository.py`.
- Financial quantities use `Numeric` / SQLAlchemy `Decimal` (spec §11.2) — **never** raw float for prices, quantities, fees, or PnL.

### CLI surface

```
s1 db init          # create/migrate database
s1 db upgrade       # alembic upgrade head
s1 db status        # current revision, table row counts
```

### Acceptance criteria

- `s1 db init` on a fresh SQLite file creates all 14 tables and applies migrations cleanly.
- `s1 db upgrade` is idempotent; re-running produces no error.
- Alembic autogenerate produces an empty diff against the current models.
- `Trade` and `Order` models carry decimal-safe fields and `client_order_id` uniqueness constraint.
- `Order` has a unique constraint preventing duplicate fills for the same exchange event ID.
- Unit tests: repository CRUD, decimal round-trip precision, uniqueness enforcement.

---

## Sprint 3 — Exchange adapter: interface + Bybit REST

**Goal:** the `ExchangeAdapter` ABC from spec §6.4 and a working Bybit implementation over CCXT REST. WebSocket is Sprint 4.

### Deliverables

- `src/system1/exchange/base.py` — abstract `ExchangeAdapter` with the exact method set from spec §6.4 (`connect`, `disconnect`, `get_markets`, `get_balance`, `get_positions`, `get_ticker`, `get_ohlcv`, `create_order`, `cancel_order`, `get_order`, `get_open_orders`, `get_my_trades`, `close_position`, `set_leverage`). All `async`.
- `src/system1/exchange/ccxt_client.py` — async wrapper over `ccxt.async_support.bybit`, symbol normalisation (`BTC/USDT:USDT` ↔ `BTCUSDT`), rate limiting, retry with jitter, timeout config.
- `src/system1/exchange/bybit.py` — `BybitAdapter(ExchangeAdapter)`; Bybit-specific linear-perpetual handling, precision extraction, testnet/production routing.
- `src/system1/exchange/errors.py` — map CCXT exceptions to platform exceptions; distinguish "unsupported operation" from "operation failed" (spec §6.4: never silently simulate unsupported operations).
- `src/system1/services/exchange_service.py` — connection lifecycle, health check, credential validation.

### CLI surface

```
s1 exchange connect        --exchange bybit [--testnet]
s1 exchange status
s1 exchange balance
s1 exchange markets        --symbol BTC/USDT:USDT [--limit 50]
s1 exchange positions
s1 exchange ticker         --symbol BTC/USDT:USDT
```

### Acceptance criteria

- `s1 exchange status` reports exchange, environment (TESTNET/PRODUCTION), REST reachability, and latency.
- `s1 exchange balance` prints total/free/used per asset with decimals preserved.
- `s1 exchange markets` lists precision, min notional, contract type for each market.
- `s1 exchange positions` returns exchange-confirmed positions (source of truth, spec §20).
- Missing credentials produce a clear actionable error, not a stack trace.
- Unit tests with a mocked CCXT client; integration test marked `@pytest.mark.integration` against Bybit testnet.

---

## Sprint 4 — Bybit WebSocket streaming + event bus

**Goal:** live market data over `pybit`, with reconnection, heartbeat, subscription restore, and duplicate/out-of-order protection (spec §6.2).

### Deliverables

- `src/system1/core/events.py` — concrete event types: `CandleClosed`, `TickerUpdated`, `TradeReceived`, `OrderBookUpdated`, `OrderSubmitted`, `OrderAcknowledged`, `OrderPartiallyFilled`, `OrderFilled`, `OrderCancelled`, `OrderRejected`, `PositionOpened`, `PositionUpdated`, `PositionClosed`, `DecisionGenerated`, `ExitTriggered`, `ConnectionLost`, `ConnectionRestored`, `StateReconciled`.
- `src/system1/core/event_bus.py` — async pub/sub with priority lanes (`market`, `execution`, `system`), per-subscriber queues, backpressure policy, graceful drain.
- `src/system1/exchange/websocket.py` — `BybitWebSocketClient`: public ticker/kline/trades/orderbook + private order/execution/position/wallet streams; heartbeat; exponential backoff reconnect; subscription restoration; message validation; exchange vs. local timestamps; monotonic sequence dedupe.
- `src/system1/market_data/streams.py` — stream manager mapping subscriptions → event bus.

### CLI surface

```
s1 stream run       --symbols BTC/USDT:USDT --timeframes 15m [--duration 60]
s1 stream status
```

### Acceptance criteria

- `s1 stream run` prints live candles as they close, and terminates cleanly on Ctrl-C.
- Forcing a disconnect triggers automatic reconnect; subscriptions are restored without operator action.
- Duplicate exchange messages do not produce duplicate events.
- Out-of-order events are rejected or reordered deterministically.
- A heartbeat miss is surfaced in `s1 stream status` as degraded, not silently ignored.

---

## Sprint 5 — Market data infrastructure

**Goal:** historical download, storage, resampling, validation, and inspection (spec §8).

### Deliverables

- `src/system1/market_data/timeframes.py` — canonical timeframe registry for all spec §8.1 intervals (`1m,3m,5m,15m,30m,1h,2h,4h,6h,8h,12h,1d,3d,1w,1M`), minute counts, native-vs-derived flags, alignment boundaries. **The `1M` distinction (calendar month) vs `1m` (minute) must be explicit and tested.**
- `src/system1/market_data/resampling.py` — resample from a lower TF to a derived TF with correct OHLCV aggregation, UTC alignment, incomplete-bucket exclusion, calendar-month boundaries.
- `src/system1/market_data/storage.py` — Parquet writer/reader partitioned by `exchange/symbol/timeframe/year-month`, plus SQLite fallback; deduplication on `(exchange, symbol, timeframe, timestamp)`; Parquet dataset manifest.
- `src/system1/market_data/downloader.py` — paginated CCXT downloader: multi-symbol, multi-timeframe, start/end, rate-limit respect, gap detection, resumability, integrity validation, download-metadata persistence.
- `src/system1/market_data/candles.py` — unified candle query API over storage (feeds CLI, API, and backtests).
- `src/system1/market_data/validation.py` — OHLCV integrity checks (high ≥ max(open,close), low ≤ min(open,close), volume ≥ 0, monotonic timestamps, correct spacing).
- `src/system1/services/data_service.py`.

### CLI surface

```
s1 data download   --exchange bybit --symbol BTC/USDT:USDT --timeframe 15m \
                   --start 2025-01-01 --end 2026-01-01 [--force]
s1 data download   --symbols BTC/USDT:USDT,ETH/USDT:USDT --timeframes 1m,5m,15m,1h,1d
s1 data update     --symbol ... --timeframe ...
s1 data status     [--symbol ...] [--timeframe ...]
s1 data inspect    --symbol BTC/USDT:USDT --timeframe 15m [--limit 20]
s1 data validate   --symbol ... --timeframe ... [--strict]
```

### Acceptance criteria

- Download resumes after interruption without duplicating candles.
- Duplicate downloads produce zero additional rows.
- Gaps are detected and reported per symbol/timeframe.
- `3m` derived from `1m` and `3d` derived from `1d` produce correct boundaries.
- `1M` candles align to calendar months; `1m` candles align to minutes. Both covered by tests.
- `s1 data inspect` shows range, count, gap count, and first/last timestamps.

---

## Sprint 6 — Features + System 1 interface + inference service

**Goal:** System 1 exposed as a swappable, versioned, deterministic interface (spec §4) with a working inference service.

### Deliverables

- `src/system1/models/base.py` — `System1Model` ABC with `evaluate_entry(...)` / `evaluate_position(...)` returning the platform decision DTOs. Must be implementable by LightGBM, XGBoost, sklearn, a neural net, or an RL policy (spec §2.1).
- `src/system1/models/contracts.py` — platform-level decision DTOs + validators. **Reuse `trader_s1.contracts` semantics** (valid action, finite floats, `[0,1]` probabilities, valid symbol, model/feature version, valid timestamp) but own the platform copy so the platform does not hard-depend on `trader_s1`.
- `src/system1/models/trader_s1_adapter.py` — adapts `SystemOneTraderModel` to `System1Model`; maps `trader_s1` feature names to the platform feature schema; enforces that the artifact's `feature_version` matches the platform schema version.
- `src/system1/features/schema.py` — feature schema registry with version, ordering, dtype, and bounds per feature. **Must cover the platform feature contract of spec §4.2** (market, trading context, historical performance, order execution) even where the current `trader_s1` artifact implements a subset — record which features are implemented vs. planned.
- `src/system1/features/builder.py` — feature construction service reusing `trader_s1.features` primitives, with point-in-time slicing enforced at the service boundary.
- `src/system1/features/validation.py` — rejects NaN/inf, missing required features, schema-version mismatch.
- `src/system1/models/inference.py` — inference engine: artifact load (independent of trading engine), model version pinning, CPU inference, latency measurement, confidence thresholds, no-trade support, safe handling of missing/invalid features.
- `src/system1/models/registry.py` + `artifacts.py` — artifact discovery, manifest parsing, activation state, rollback.
- `src/system1/services/decision_service.py` — evaluate → validate → persist decision → return. **Persistence of every decision is mandatory (spec §11.2).**

### CLI surface

```
s1 model list
s1 model inspect       --model trader-s1
s1 model evaluate      --model trader-s1 --symbol BTC/USDT:USDT --timeframe 15m [--offline]
s1 trade decisions     --symbol ... [--limit 20] [--json]
```

### Acceptance criteria

- `s1 model evaluate` returns a valid, persisted decision with model/feature versions.
- Inference latency is reported and the `<100 ms` configured timeout is enforced.
- An invalid prediction is rejected by the validator and never reaches the execution layer.
- If no model is activated, `s1 model evaluate` **reports the model is unavailable** — it does not substitute arbitrary rules and call them System 1 (spec §21 Phase 3).
- Feature schema and artifact `feature_version` mismatch is a hard error with an actionable message.
- Unit tests: schema mismatch, invalid output rejection, missing-model path, latency measurement, feature-version pinning.

---

## Sprint 7 — Model training, registry, activation

**Goal:** training as a separate operation from inference, with a versioned registry and explicit activation (spec §10).

### Deliverables

- `src/system1/models/training.py` — training pipeline: dataset extraction → feature construction → target generation → dataset validation → chronological split → training → evaluation → artifact persistence → registration.
  - **Trade-level dataset** (completed trade records) **and market-level dataset** (observations at each historical decision timestamp) must both exist as distinct builders (spec §10.2).
  - The market-level dataset is required for a generalisable entry model; trade-level alone is insufficient.
- `src/system1/models/registry.py` — model records: name, version, training timestamp, feature schema version, dataset reference, training period, evaluation metrics, artifact location, deployment status; rollback support.
- `src/system1/models/artifacts.py` — artifact format + integrity checksum; load independent of the trading engine.
- `src/system1/legacy_import/freqtrade_adapter.py` — read the Freqtrade-format SQLite corpus **through an adapter** into the platform domain model. The platform must not couple to Freqtrade internals (spec §21 implementation note 3).
- `src/system1/services/training_service.py` — async job wrapper with progress reporting (the future API will need it; spec §13.6).

### CLI surface

```
s1 model train       --dataset market-level --timeframe 15m [--start ...] [--end ...]
s1 model evaluate    --model trader-s1 --split holdout
s1 model list
s1 model activate    --model trader-s1
s1 model deactivate  --model trader-s1
s1 model rollback    --model trader-s1
```

### Acceptance criteria

- Training never runs automatically during live trading (spec §4.4).
- Chronological splits only; train/test leakage impossible by construction; walk-forward validation supported.
- Training run is reproducible: same dataset + same seed → identical metrics.
- A live model cannot be replaced without explicit `activate`; activation is recorded with provenance.
- `s1 model list` shows version, feature version, status, and evaluation metrics.
- The current `models/trader_s1_15m` artifact is importable into the registry without retraining.

---

## Sprint 8 — Risk engine + kill switch

**Goal:** a risk engine that can reject a valid System 1 decision (spec §5).

### Deliverables

- `src/system1/risk/limits.py` — Pydantic `RiskLimits` model with every control from spec §5: max open positions, max stake per trade, max total exposure, max leverage, max daily loss, max drawdown, max consecutive losses, max exposure per pair, min confidence, min expected return, min min R:R, min available balance, liquidation-distance protection, max order size, emergency halt.
- `src/system1/risk/exposure.py` — exposure, equity, daily-loss, drawdown, consecutive-loss computations from persisted state.
- `src/system1/risk/engine.py` — `RiskEngine.evaluate(decision) -> RiskAssessment` (approved / rejected with reason codes). **A model prediction is not an authorization to trade.**
- `src/system1/risk/kill_switch.py` — global kill switch: stop new orders, cancel eligible outstanding orders, preserve positions unless emergency-liquidation policy is explicitly enabled, record the event, require explicit operator authorisation to resume.
- `src/system1/services/risk_service.py`.

### CLI surface

```
s1 risk status
s1 risk configure    --set max_daily_loss_pct=2.0 --set max_open_positions=3
s1 risk halt         [--reason "operator request"]
s1 risk resume       --confirm
```

### Acceptance criteria

- A valid `GO_LONG` decision exceeding max stake or max exposure is **rejected** with a reason code.
- `s1 risk halt` blocks subsequent order submission and cancels eligible open orders.
- `s1 risk resume` refuses to run without `--confirm`, and the halt/resume events are persisted and auditable.
- All limits are configurable and validated (out-of-range values rejected at config time).
- Unit tests: each limit rejects its violation; kill switch is idempotent; resume requires authorisation.

---

## Sprint 9 — Order manager and exchange submission

**Goal:** full order lifecycle with idempotent, persisted submission (spec §7).

### Deliverables

- `src/system1/execution/orders.py` — order DTOs and the lifecycle state machine from spec §7.1:
  `CREATED → VALIDATED → SUBMITTED → ACKNOWLEDGED → PARTIALLY_FILLED → FILLED`, with terminal `CANCELLED | REJECTED | EXPIRED | FAILED`.
  **One trade may contain multiple orders; order and trade are distinct entities.**
- `src/system1/execution/order_validator.py` — exchange availability, symbol precision, min order size, available balance, risk constraints, idempotency identifier generation.
- `src/system1/execution/order_manager.py` — submission, cancellation, status refresh, client-generated `client_order_id`, duplicate prevention, partial-fill handling updating actual quantity and average execution price.
- `src/system1/execution/fills.py` — fill aggregation, average-price computation, fee and funding accounting (decimal-safe).
- `src/system1/execution/engine.py` — orchestration: approved instruction → validate → risk → idempotency → submit → persist → monitor events.
- `src/system1/services/execution_service.py` + `order_service.py`.

### CLI surface

```
s1 order submit   --symbol BTC/USDT:USDT --side buy --type market --amount 0.01 [--price ...] [--reduce-only]
s1 order cancel   --order-id <id>
s1 order status   --order-id <id>
s1 order list     [--status open] [--symbol ...]
```

### Acceptance criteria

- Every submitted order is persisted **before** the exchange call, and again after the response (spec §11.2).
- Re-running the same submission with the same idempotency key does **not** create a second exchange order.
- Partial fills update the position's actual quantity and average execution price correctly.
- A rejected-by-risk order is never sent to the exchange.
- `s1 order status` reflects exchange-confirmed state, not just local intent.
- An order is never reported as "succeeded" before exchange confirmation (spec §22.19).

---

## Sprint 10 — Position manager + exchange reconciliation

**Goal:** positions reflect exchange reality, exits work, and restarts recover cleanly (spec §7.3, §7.4, §6.3).

### Deliverables

- `src/system1/execution/position_manager.py` — per-event loop: update market state → reconstruct features → invoke System 1 → validate → apply risk → execute approved action → persist event. Also places exchange-side stop-loss where supported (spec §7.3: protection must not depend solely on the app staying connected).
- `src/system1/exchange/reconciler.py` — reconciliation against exchange REST: local vs exchange orders, positions, balances; discrepancy reporting; recovery of missed candles; resume only after consistency is established.
- `src/system1/execution/exits.py` — exit instruction handling: identify actual open position, correct closing side, actual remaining quantity, reduce-only where supported, monitor fills, update local position, record realised PnL and fees, close the trade **only when the exchange confirms closure** (spec §7.4).
- `src/system1/services/position_service.py` + `reconciliation_service.py`.
- Startup recovery path: on process start, reconcile before accepting new decisions.

### CLI surface

```
s1 trade open      --symbol BTC/USDT:USDT --side long --stake 100 --leverage 1
s1 trade close     --symbol BTC/USDT:USDT [--portion 1.0]
s1 trade status
s1 trade list      [--open]
s1 exchange reconcile
```

### Acceptance criteria

- An exit order does **not** mark the position closed until the exchange confirms the fill.
- Exit orders use reduce-only semantics where the exchange supports it.
- On restart with open positions, the platform reconciles and recovers without duplicating positions.
- An unexpected exchange position (unknown locally) is detected and reported.
- Exchange-confirmed state wins over local state for live positions (spec §20).
- Reconciliation discrepancies are logged, persisted, and surfaced in `s1 exchange reconcile` output.

---

## Sprint 11 — Backtesting engine

**Goal:** backtests that use the **same** System 1 inference interface as live trading, with no lookahead (spec §9, §21 implementation note 1).

### Deliverables

- `src/system1/backtesting/engine.py` — event-driven replay over stored candles, driving the same `System1Model` protocol and the same feature builder as live.
- `src/system1/backtesting/simulator.py` — execution simulation: market-order slippage, limit-order fill rules, exchange fees, funding-rate costs for perpetuals, configurable execution delay, partial fills. **Must not assume every order fills at the candle close.**
- `src/system1/backtesting/broker.py` — simulated account, positions, balances, equity curve.
- `src/system1/backtesting/validation.py` — lookahead detection: features computed only from data at/before the decision timestamp; incomplete candles excluded; chronological evaluation; walk-forward splits with no train/test overlap.
- `src/system1/backtesting/metrics.py` — every metric in spec §9.4: net/gross profit, total fees, funding costs, win rate, profit factor, Sharpe, Sortino, Calmar, max drawdown, average trade return, avg win, avg loss, expectancy, trade count, avg holding period, consecutive wins/losses, long performance, short performance, equity curve.
- `src/system1/analytics/reporting.py` — export to JSON, CSV, and Markdown.
- `src/system1/analytics/performance.py` — realised performance aggregation (net/gross profit, win rate, profit factor, per-direction split) from persisted trades.
- `src/system1/analytics/equity.py` — equity and exposure history, persisted into `equity_snapshots`.
- `src/system1/services/backtest_service.py` + `portfolio_service.py`.

### CLI surface

```
s1 backtest run      --model trader-s1 --symbol BTC/USDT:USDT --timeframe 15m \
                      --start 2025-01-01 --end 2026-01-01 --stake 100 --leverage 1
s1 backtest matrix   --model trader-s1 --symbol BTC/USDT:USDT \
                      --timeframes 1m,3m,5m,15m,30m,1h,4h,1d,3d,1M
s1 backtest compare  --run-id a --run-id b
s1 backtest report   --run-id <id> [--format markdown|json|csv]
s1 portfolio status
s1 portfolio equity
s1 portfolio exposure
s1 portfolio performance
```

### Acceptance criteria

- Backtest and live inference share one model interface and one feature builder — verified by a test that runs both against the same input and asserts identical decisions.
- No lookahead: a test that mutates future candles and asserts identical earlier decisions.
- Reproducible: same inputs → identical metrics.
- When stop-loss and take-profit are both touched in one candle and the sequence is unknowable, the conservative assumption is used (spec §9.2).
- Results are comparable across timeframes from `s1 backtest matrix`.
- Reports export to all three formats.
- `s1 portfolio performance` reconciles against the sum of persisted realised PnL (off-by-zero is a test failure).
- `s1 portfolio exposure` reports current exposure per symbol and in aggregate, consistent with `s1 risk status`.

---

## Sprint 12 — Paper trading loop

**Goal:** continuous operation against live market data with simulated execution (spec §21 Phase 6).

### Deliverables

- `src/system1/trading/loop.py` — continuous trading loop: subscribe → consume events → evaluate → risk-check → execute → persist. Graceful shutdown (SIGINT) that leaves exchange-side protection intact.
- `src/system1/execution/paper_broker.py` — simulated order execution for paper mode, using the same `OrderManager` interface as live execution.
- `src/system1/trading/supervisor.py` — process-level supervision: heartbeat, health checks, restart recovery.
- `src/system1/services/trading_service.py` — start/stop/status for the loop; mode is `paper` by default.

### CLI surface

```
s1 trade start   --mode paper --symbols BTC/USDT:USDT,ETH/USDT:USDT --timeframes 15m
s1 trade stop
s1 trade status
```

### Acceptance criteria

- The loop runs continuously and generates decisions from live market data.
- Paper positions are persisted and survive restart.
- Exits are triggered by System 1 position decisions.
- `s1 trade status` shows mode, symbols, uptime, decisions/min, open positions, last heartbeat.
- Stopping the process does not leave unprotected simulated positions and does not affect exchange state.
- All decisions and orders in paper mode are recorded with `trading_mode = paper`.

---

## Sprint 13 — Live trading enablement + operational hardening

**Goal:** live mode that cannot be activated accidentally, with operational reporting (spec §21 Phase 7).

### Deliverables

- Live-mode authorisation: explicit config flag + `--confirm-live` CLI flag + non-empty confirmation phrase; credentials required; risk profile required; all three must be present or the command refuses to start.
- Live reconciliation loop: periodic exchange-vs-local reconciliation; on discrepancy, halt new entries and alert.
- Exchange-side protection enforcement: verify stop-loss presence for every open position; auto-repair or halt.
- Operational reporting: `s1` root status dashboard (spec §19 layout).
- Graceful shutdown and crash recovery drills.

### CLI surface

```
s1 trade start   --mode live --symbols BTC/USDT:USDT --timeframes 15m --confirm-live
s1 status
```

### Acceptance criteria

- `s1 trade start --mode live` **without** `--confirm-live` refuses to start with a clear message.
- Live mode refuses to start without valid credentials and a configured risk profile.
- Testnet integration suite passes before live is enabled.
- Order-duplication and restart-recovery tests pass.
- Risk controls are demonstrably operational (kill switch halts live order flow).
- The root `s1 status` dashboard renders the spec §19 sections (SYSTEM 1 / ACCOUNT / SYSTEM 1 / RISK).

---

## Sprint 14 — REST API + frontend (last)

**Goal:** expose the existing application services over `/api/v1` and build the web frontend on top.

### Deliverables

- `src/system1/api/app.py` — FastAPI application, versioned `/api/v1` routes exactly as listed in spec §13.
- `src/system1/api/schemas/` — request/response models matching the platform DTOs.
- `src/system1/api/routes/` — status/health, markets/candles/indicators, trades, orders, decisions, models, account/portfolio, backtests, risk.
- `src/system1/api/auth.py` — API authentication.
- `src/system1/api/ws.py` — WebSocket endpoints from spec §13.10 (`/ws/v1/market/{symbol}`, `/ws/v1/trades`, `/ws/v1/orders`, `/ws/v1/decisions`, `/ws/v1/portfolio`, `/ws/v1/system`), broadcast from the **same event bus** the CLI consumes.
- Frontend application (separate directory, e.g. `frontend/`) implementing the operational dashboard.

### Acceptance criteria

- **The CLI continues to work independently of the API.** The API is a second consumer of the same services, not a replacement.
- No trading logic is implemented inside route handlers (spec §13).
- Chart-ready OHLCV endpoint supports every timeframe including derived intervals (spec §13.2).
- WebSocket events originate from the platform event bus, not from a parallel data path.
- Frontend consumes only `/api/v1` and `/ws/v1`.

---

## Sprint 15 — Onboarding, preflight, and configuration truth (generalization)

**Goal:** a user who clones the repo reaches paper trading in three commands, and every misconfiguration is caught *before* the loop starts instead of surfacing as runtime rejections or `n/a` telemetry.

**Motivation (observed failures this generalizes):** `max_order_size: 1000` below the per-trade stake passed schema validation and would have rejected every trade at runtime; `s1 config show` shows YAML values while the loop actually runs with DB-pinned risk overrides (`risk.limits.overrides`); a symbol that does not resolve on the exchange fails lazily as a repeating kline `ExchangeError` instead of at startup.

### Deliverables

- `src/system1/services/onboarding_service.py` + `s1 bootstrap` — one command that: creates/migrates the DB, imports and activates the configured model artifact, runs semantic config validation, probes the exchange connection, resolves **every** configured symbol against the exchange's markets (fail-fast list naming unresolved symbols), runs the offline inference smoke check, measures real inference latency against the configured timeout, and prints a go/no-go report (table + `--json`).
- `s1 config effective` — resolved values **with provenance per key**: `default.yaml` / profile / env var / DB override / CLI flag. Surfaces the `risk.limits.overrides` pins that silently shadow YAML edits.
- `s1 doctor` — health checks: DB writable + WAL mode, credential *presence* (never values), artifact manifest vs platform feature schema, per-symbol last-candle age, clock skew vs exchange timestamp, `config/physics.yaml` parseability.
- `s1 trade preflight` — runs `RiskEngine.evaluate` against synthetic worst-case snapshots (max stake × max slots, depleted balance, max drawdown, max consecutive losses) and reports every knob that would reject; must catch the order-cap/stake-cap class before any money moves.

### CLI surface

```
s1 bootstrap                     [--json]
s1 config effective              [--json]
s1 doctor                        [--json]
s1 trade preflight               [--json]
```

### Acceptance criteria

- Fresh clone: `s1 bootstrap && s1 trade start` reaches paper trading with no other step.
- A config where the order-size cap is below the stake cap fails `s1 trade preflight` with the exact reason code the loop would emit (`ORDER_SIZE_EXCEEDS_LIMIT`).
- `s1 config effective` shows `db-override` as the source for pinned risk fields, matching `s1 risk status`.
- An unresolved symbol fails `s1 bootstrap` with the symbol named, before the loop ever starts.
- Unit tests: provenance resolution (all four sources), preflight rejection matrix, doctor checks with injected failures.

---

## Sprint 16 — Model provenance, cold start, and self-calibration (generalization)

**Goal:** a cloner can trade without the operator's trade history, and can grow into **their own** calibrated model from their own paper record.

**Motivation:** `trader_s1` is calibrated on the operator's 850-trade ledger; its `directional_logit_bias` is fitted to the operator's label imbalance and must not be inherited blindly. `scripts/build_and_calibrate_s1.py` hardcodes operator corpus strategy filters, fee constants, and sibling-project `.env` paths — none of which generalizes.

### Deliverables

- Artifact provenance block in `manifest.json`: corpus reference, teacher model + labeled counts, operator identity, gate/bias settings at fit time. The loader prints a provenance banner when an artifact was calibrated on a different operator/corpus.
- Shipped artifacts reset `entry_directional_logit_bias` to `0.0` (operator-fitted priors are not transferable); documented in the manifest.
- Cold-start mode: `s1 model bootstrap --cold-start` registers a gates-only configuration (raw pooled probabilities, isotonic calibration disabled, neutral gates) with an explicit calibration-caveat banner — paper trading works with no ledger at all.
- Feature-vector persistence: entry and position feature vectors stored per decision (`decision_features` table, JSON column on `system1_decisions`), so a user's live paper history becomes usable calibration data.
- `s1 model calibrate --from-ledger <freqtrade.sqlite> [--strategy ...] [--timeframe ...]` — wraps `scripts/build_and_calibrate_s1.py` through `training_service.py` with: minimum-sample gates (≥ 200 closed trades, ≥ 40 per class, both directions represented) and an explicit refusal showing current counts; no hardcoded strategy filters; fee read from config, not a constant; `.env` loaded via platform settings only (delete the sibling-project path hack).
- Artifact activation stays explicit (`s1 model activate`); calibration never replaces a live model silently (spec §4.4).

### CLI surface

```
s1 model bootstrap    --cold-start
s1 model calibrate    --from-ledger docs/tradesv3binance.sqlite [--strategy Strategy312rl] [--timeframe 1]
s1 model provenance   --model trader_s1_15m [--json]
```

### Acceptance criteria

- Fresh clone with no ledger: cold-start paper trading runs with a visible uncalibrated-model banner.
- A 314-row ledger fails `s1 model calibrate` with the exact sample counts and the threshold.
- A qualifying ledger produces an artifact with provenance; activation requires the explicit command.
- Every persisted decision carries its feature vector (round-trip test).
- The operator-path `.env` hack is gone; teacher credentials come from the platform settings only.

---

## Sprint 17 — Pluggable feature schemas + teacher distillation (generalization, advanced)

**Goal:** an advanced user can change the **shape of the inputs** to match the kind of model they run, and calibrate it from their own data plus a TypeSafe Jev teacher configured type-safely in `.env` — with cost awareness, resumability, and no silent degradation.

### Deliverables

- **Feature schema YAML** (`config/feature_schemas/<name>.yaml`): per-feature `name`, `kind` (price / returns / indicator / volatility / volume / context / execution), computation spec referencing closed-bar primitives in `trader_s1.features` (field, window, transform, params), `dtype`, and `bounds`. `FEATURE_VERSION` is derived from the schema content hash. Custom schemas register beside the built-in one; `System1Model` implementations declare the schema they require in their manifest, and inference enforces the match (extends `SCHEMA.assert_version` to user schemas). No-leakage rules apply to schema-defined features: a feature whose window crosses the decision timestamp fails validation by construction.
- `s1 features validate --schema <name>` — materializes the schema over a candle sample: NaN/inf/bounds report, plus a point-in-time check (mutate candles after the decision timestamp → features must be unchanged).
- **Type-safe teacher settings** (`TeacherSettings` in `core/settings.py`): `SYSTEM1_TEACHER__API_KEY` (compat: legacy `TYPESAFE_API_KEY`), `SYSTEM1_TEACHER__BASE_URL`, `SYSTEM1_TEACHER__MODEL`, `SYSTEM1_TEACHER__TIMEOUT_SECONDS`, `SYSTEM1_TEACHER__BLEND_WEIGHT`. Documented in `.env.example`; the sibling-project `.env` path hack in `build_and_calibrate_s1.py` is deleted.
- `s1 teacher check` — availability ping (`JevTeacherClient.is_available()` + one no-cost state query), printing the resolved model id and base URL; refuses with the exact missing env key otherwise.
- `s1 model calibrate --teacher jev [--teacher-cache <path>] [--blend-weight 0.45] [--confirm-cost]` — distillation through `training_service.py` with: resumable per-state cache (the existing `data/distill/jev_cache_*.json` format), **cost estimate printed before any paid call** (unlabeled states × per-call estimate, requiring `--confirm-cost`), and blend weights as config (default preserved: 45 % teacher / 55 % realized outcome). The artifact manifest records teacher model, labeled counts, and blend weights.
- Loud degradation: if a teacher is requested but unavailable, calibration **refuses** naming the missing env key — the current silent empirical-only fallback becomes an explicit `--no-teacher` opt-in.

### CLI surface

```
s1 features validate   --schema custom_15m [--symbol BTC/USDC:USDC] [--json]
s1 teacher check       [--json]
s1 model calibrate     --from-ledger ... --teacher jev [--blend-weight 0.45] [--confirm-cost] [--no-teacher]
```

### Acceptance criteria

- A user-authored schema with three custom features passes `s1 features validate` (including the future-candle mutation check), calibrates with ledger + teacher key, activates, and the loop serves the resulting artifact.
- Artifact/feature-schema mismatch is a hard error naming both versions.
- Teacher unavailable → refusal naming `SYSTEM1_TEACHER__API_KEY`; `--no-teacher` is the only silent path.
- An interrupted distillation resumes from cache without re-paying for labeled states.
- A paid run without `--confirm-cost` is refused with the estimate.

---

## Sprint 18 — Distributed-user operational hardening (generalization)

**Goal:** a user running the loop unattended gets resilient behavior and proactive alerts instead of silently degraded telemetry.

**Motivation (observed):** a transient Bybit kline error incremented the global error counter while other symbols kept trading; `INCREASE_POSITION` bypassed the risk engine until it was routed through it; the PnL script needed bespoke `XPERP` symbol hacks; funding fees have a schema column but are never accrued.

### Deliverables

- **Per-symbol circuit breaker**: N consecutive symbol-level fetch/processing failures → automatic pair lock (`PairLockRepository`) + notification, while other symbols keep trading; the lock clears on recovery or manually via `s1 risk unlock`.
- **Funding accrual** in the paper broker at the exchange funding interval (the `funding_fees` column already exists and is currently never written).
- **Resolved-symbol persistence**: store the exchange-side symbol id, precision, and min-notional on the trade row at entry; all reporting (PnL script, periodic report) reads the loop's marks or the adapter instead of re-deriving exchange ids (retires the `XPERP` hack as a special case).
- **Notifications**: `s1 notify test`; webhook/Telegram dispatch on kill switch, daily-loss halt, consecutive-loss lockout, and repeated errors. Secrets from `.env` only; failures to notify are logged, never fatal.
- Troubleshooting documentation covering the observed failure modes (see README §Troubleshooting).

### CLI surface

```
s1 notify test         [--channel webhook|telegram] [--json]
```

### Acceptance criteria

- A symbol returning errors is auto-pair-locked after N failures; other symbols continue trading; the lock appears in `s1 risk locks`.
- A paper position held across a funding timestamp shows accrued funding in its PnL.
- Trade rows carry the resolved exchange symbol id; the PnL script needs no per-exchange id derivation for any configured symbol.
- A kill-switch activation dispatches a webhook in test mode; notification failure does not block the halt.

---

## Sprint 19 — Reporting & observability (shipped 2026-12-03)

**Spec:** [docs/reporting.md](reporting.md). Centralized output rendering so monitoring commands print readable terminal tables by default while JSON stays available for automation.

**Deliverables (all shipped):**

- `src/system1/cli/output.py` — dispatcher: `render(data, output_format)` for `table | json | csv` (unknown formats degrade to JSON) and `emit(payload, rows_key, ...)` for `{"trades": [...], "count": N}`-shaped payloads (table/csv render the rows; JSON preserves the full legacy payload verbatim).
- `src/system1/cli/table.py` — Rich tables: colorized side/PnL/status cells, `OPEN`/`CLOSED` states, right-aligned numerics, timestamp shortening, nested status dicts flattened to dotted keys (`limits.max_open_positions`), empty states, summary lines, full width when piped (Rich's 80-col non-TTY truncation bypassed).
- `src/system1/cli/formatters.py` — presentation-only helpers (Decimal precision is preserved end-to-end; conversion happens at the display edge).
- Wired commands (`--format table|json|csv`, table default on the read/report surface): `trade list/decisions/status`, `risk status/locks`, `portfolio status/equity/exposure/performance`, `order list/status`. Mutating commands (`trade open/close/start/stop`, `risk configure/halt/...`, `order submit/cancel`) keep their JSON contract for automation.
- Trade tables carry a summary header **above** the table: `Trades N | Total Profit ±X | Long N (open X, closed Y) | Short N (open X, closed Y)`, computed over the listed (filtered) rows.
- `make trade-list|trade-open|trade-decisions|trade-status` accept `FORMAT=table|json|csv` (e.g. `make trade-list FORMAT=csv`).

**Definition of done (met):** `make trade-list` prints the §4 column table without UUIDs; `--format json` returns the exact pre-Sprint-19 payload (`json.loads` clean, no Rich styling); `--format csv` uses stable headers with empty cells for missing values; existing tests unchanged and green; 27 new tests in `tests/unit/test_cli_output.py` + `tests/cli/test_reporting.py`.

---

## Sprint 20 — Backtesting replay & reconciliation (forecast engine; shipped 2026-12-03, phase report in [docs/reports/sprint-20.md](reports/sprint-20.md))

**Philosophy — build the engine backwards.** A backtester is only useful for
forecasting if it is first *proven* to reproduce reality. This sprint develops
the engine in reverse: it must consume the trader's own historical trades and
regenerate the recorded net total PnL to the cent. Only then does its
forecasting mode earn any credibility. A user who has never traded can
hand the engine their own (or the operator's) ledger and get a cost-accurate
reconciliation before trusting any forward projection.

**Motivation (observed):**

- Sprint 11 shipped `s1 backtest run|matrix|compare|report` (single-symbol,
  model-in-the-loop) but its accounting (`simulator.py`) has never been proven
  byte-identical to the live loop's `net = gross - open_fee_share - close_fee`
  (`src/system1/trading/loop.py:880`).
- The live paper ledger `data/system1.db` accumulates reconciliation corpus as
  the trader runs (19 trades at sprint-writing time).
- Freqtrade-format ledgers (`docs/tradesv3rotichUSDT10.sqlite` — 302 trades,
  `docs/tradesv3binance.sqlite` — 747) already drive calibration; they are the
  *generic* import format external traders bring.

**Two tiers (agreed contract):**

- **Tier A — fill-level reconciliation (the proof).** Replay *recorded fills*
  from a ledger through the simulator's accounting and require the net total
  PnL to match the ledger's to the cent. No model, no candles, no lookahead:
  the replay reads only entry/exit prices, quantity, fees, and direction
  already on the trade rows.
- **Tier B — decision-level forecasting (the payoff).** Re-run the model over
  historical candles with the same gates the loop uses and produce a forward
  forecast report with statistical tolerance bands. Explicitly in-sample;
  never claims held-out performance.

**Deliverables:**

1. **Shared accounting module** — `src/system1/execution/accounting.py`:
   extract the loop's fill/net primitives (`open_fee`, `close_fee`,
   slipped fill price, `net = gross - open_fee_share - close_fee`) into one
   module consumed by *both* `trading/loop.py` and the replay engine, so
   "mirror the trader" is structural, not aspirational. `loop.py` switches to
   it behind the existing test suite (behaviour byte-identical; safe because
   the running trader only picks the change up on restart).
2. **Ledger adapters** — `src/system1/backtesting/ledgers.py`:
   `System1LedgerAdapter` (reads `trades`/`orders` from `data/system1.db`,
   read-only SQLite URI) and `FreqtradeLedgerAdapter` (Freqtrade sqlite:
   `open_rate`/`close_rate`/`fee_open`/`fee_close`/`amount`). Both emit
   `RecordedTrade` records. **Point-in-time rule:** adapters use recorded
   fill prices only — never `max_rate`/`min_rate` (whole-hold excursions are
   post-close knowledge; see REBUTTAL.md).
3. **Replay engine** — `src/system1/backtesting/replay.py`:
   `ReplayEngine.replay(trades) -> ReconciliationReport` with per-trade
   replayed net, absolute/relative delta, and ledger-level summary (total
   recorded vs replayed net, max/mean |delta|, fee-drag bps, PASS/FAIL at
   tolerance, default 0.01 USDT).
4. **Cost-model calibration** — reconciliation against *foreign* ledgers
   (different fee/slippage reality) reports realized cost bps vs the model's
   5.5 taker + 2 slippage and emits `cost_model.json`; Tier B consumes it so
   forecasts use measured costs, not assumed ones.
5. **Tier B forecast** — extend `BacktestEngine` to multi-symbol portfolio
   replay with one shared balance, position-head exits (HOLD/EXIT/REDUCE/
   INCREASE + `min_hold` grace parity), stop/TP via candle touch with the
   loop's distance math, risk gates via the same `RiskEngine`, optional
   funding per symbol (default 0, flagged in the report). Output: expected
   trades/period, WR, PF, net PnL with bootstrap CI, cost breakdown
   (fees/slippage/funding), sensitivity to ±1 bps cost error. Every report
   carries the in-sample caveat and states no held-out split.
6. **CLI** (Sprint 19 renderer, `--format table|json|csv`):
   - `s1 backtest reconcile --ledger data/system1.db [--tolerance 0.01]` —
     Tier A report; non-zero exit on FAIL.
   - `s1 backtest forecast --symbols ... --timeframe 15m --start ... --end ...
     --stake ... [--cost-model cost_model.json] [--report out.md]` — Tier B.

**Files to create/modify:** `src/system1/execution/accounting.py` (new),
`trading/loop.py` (consume accounting), `backtesting/ledgers.py` (new),
`backtesting/replay.py` (new), `backtesting/engine.py` (multi-symbol + funding),
`backtesting/simulator.py` (route through accounting), `services/backtest_service.py`,
`cli/backtest.py` (two commands), `tests/backtesting/` (adapters, replay parity,
forecast smoke), `TRADER_ENG_SPEC.md` §9 (accounting module + replay contract).

**Acceptance criteria:**

- `s1 backtest reconcile --ledger data/system1.db` prints PASS with total net
  delta 0.00 at default tolerance; every per-trade |delta| ≤ 0.01 USDT.
- Freqtrade ledgers reconcile on prices/quantities; fee deltas surface as
  cost-model calibration (reported, not failures).
- A seeded fixture ledger with a known hand-computed net reconciles exactly
  (unit-level proof of the shared accounting module).
- `s1 backtest forecast` runs multi-symbol over cached candles with model
  gates; the report shows CI + cost breakdown + in-sample caveat.
- Regression: full loop test suite stays green after the accounting extraction.
- No command in this sprint touches the running trader's DB write path.

**Definition of done:**

```
- [x] s1 backtest reconcile + s1 backtest forecast exist and match this guide's command table
- [x] pytest green, including new tests for adapters, replay parity, forecast smoke (133 passed)
- [x] system1.db reconciliation PASS at 0.01 tolerance (evidence in docs/reports/sprint-20.md)
- [x] No CLI import reachable from core/domain packages
- [x] Phase report written to docs/reports/sprint-20.md
```

---

## 4. Command reference

The canonical CLI surface. `s1 <group> --help` must match this table at all times.

| Group | Commands |
| --- | --- |
| `exchange` | `connect`, `status`, `balance`, `markets`, `positions`, `ticker`, `reconcile` |
| `data` | `download`, `update`, `status`, `inspect`, `validate` |
| `model` | `train`, `evaluate`, `list`, `inspect`, `activate`, `deactivate`, `rollback`, `bootstrap`, `calibrate`, `provenance` |
| `trade` | `start`, `stop`, `status`, `decisions`, `open`, `close`, `list`, `preflight` |
| `order` | `submit`, `cancel`, `status`, `list` |
| `backtest` | `run`, `matrix`, `compare`, `report`, `reconcile`, `forecast` |
| `portfolio` | `status`, `equity`, `exposure`, `performance` |
| `risk` | `status`, `configure`, `halt`, `resume`, `reset-overrides`, `lock`, `unlock`, `locks` |
| `config` | `show`, `validate`, `effective` |
| `db` | `init`, `upgrade`, `status` |
| `stream` | `run`, `status` |
| `features` | `validate` |
| `teacher` | `check` |
| `notify` | `test` |
| `api` | `serve` |

Root-level commands: `s1 status` — the operational dashboard (spec §19 layout, Sprint 13); `s1 bootstrap` and `s1 doctor` — onboarding and health checks (Sprint 15).

**Command ownership.** Each command is added to the app in the sprint that owns it — never earlier as a stub, and never later as an orphan:

| Sprint | Commands introduced |
| --- | --- |
| 1 | `config show`, `config validate` |
| 2 | `db init`, `db upgrade`, `db status` |
| 3 | `exchange connect`, `exchange status`, `exchange balance`, `exchange markets`, `exchange positions`, `exchange ticker` |
| 4 | `stream run`, `stream status` |
| 5 | `data download`, `data update`, `data status`, `data inspect`, `data validate` |
| 6 | `model list`, `model inspect`, `model evaluate`, `trade decisions` |
| 7 | `model train`, `model activate`, `model deactivate`, `model rollback` |
| 8 | `risk status`, `risk configure`, `risk halt`, `risk resume` |
| 9 | `order submit`, `order cancel`, `order status`, `order list` |
| 10 | `trade open`, `trade close`, `trade status`, `trade list`, `exchange reconcile` |
| 11 | `backtest run`, `backtest matrix`, `backtest compare`, `backtest report`, `portfolio status`, `portfolio equity`, `portfolio exposure`, `portfolio performance` |
| 12 | `trade start`, `trade stop` |
| 13 | `status` *(root dashboard command)* |
| 14 | `api serve` |
| 15 | `bootstrap` *(root)*, `config effective`, `doctor` *(root)*, `trade preflight` |
| 16 | `model bootstrap`, `model calibrate`, `model provenance` |
| 17 | `features validate`, `teacher check`, `notify test` *(moved from 18: teacher/settings group)* |
| 18 | funding accrual + circuit breaker + resolved-symbol persistence *(behavioural; no new commands)* |
| 19 | unified output rendering — `--format table|json|csv` on trade/risk/portfolio/order reporting commands *(shipped)* |
| 20 | `backtest reconcile`, `backtest forecast` |

*Note:* `risk reset-overrides`, `risk lock/unlock/locks`, and `model train` already shipped with Sprints 8/10/7 respectively; the table above lists only new commands.

The root `s1 --help` lists only the groups that exist at that point in the programme.

---

## 5. Cross-cutting rules

### 5.1 Dependency direction

```
cli/  ──▶  services/  ──▶  domain modules  ──▶  (none)
                              │
                              ├──▶  persistence/
                              ├──▶  exchange/
                              ├──▶  models/
                              ├──▶  risk/
                              └──▶  market_data/
```

- Domain modules never import from `cli/`, `api/`, `typer`, `rich`, `fastapi`.
- `trader_s1` is imported only by `src/system1/models/trader_s1_adapter.py` and `scripts/`.
- Enforce with a test that walks the import graph.

### 5.2 Event-driven core

Every state-changing action in live mode flows through the event bus (spec §2.3). Events that affect trading state or auditability are persisted.

### 5.3 Safety invariants (non-negotiable)

1. A prediction is not an authorisation — the risk engine gates every order.
2. An order is not successful until the exchange confirms it.
3. A position is not closed until the exchange confirms closure.
4. The exchange is the source of truth for live positions; the local DB is a cache + audit log.
5. `DO_NOTHING` and `HOLD` are first-class outcomes; the model must be allowed to abstain.
6. Live mode is unreachable without explicit, multi-part authorisation.
7. No credential ever reaches logs, the DB, or a git-tracked file.

### 5.4 Testing strategy

| Test type | Scope | Runs in CI |
| --- | --- | --- |
| Unit | features, decision validation, risk maths, order validation, timeframe conversion, resampling, PnL/fees/funding, position transitions | Yes |
| Contract | System 1 output schema, exchange adapter conformance (all adapters satisfy the same ABC) | Yes |
| Integration (mocked) | CLI → service → repository flows with a fake exchange | Yes |
| Integration (testnet) | Bybit auth, markets, balance, positions, order submit/cancel, partial+full fills, close, stop-loss, WS reconnect, REST reconciliation | Manual / nightly, **never with live credentials** |
| Backtest | lookahead absence, chronological ordering, fee accounting, sizing, short-side maths, stop execution, monthly boundaries, 3m/3d resampling, live/backtest feature parity | Yes |
| Safety | duplicate order prevention, disconnect during submission, restart with open positions, unexpected exchange positions, missing market data, invalid model output, risk-limit violations, kill switch, failed cancellation | Yes |

### 5.5 Observability

Structured logs (structlog) with JSON output for automation and a pretty mode for humans. Every CLI command supports `--json` for machine-readable output. Track inference latency, feature-generation latency, WebSocket latency, REST latency, order-ack latency, fill latency, reconnects, model errors, reconciliation discrepancies (spec §19).

### 5.6 Configuration and secrets

YAML config with environment-variable overrides (Pydantic Settings). Precedence: environment > profile YAML > `default.yaml` > code defaults. Secrets only from environment (`SYSTEM1_EXCHANGE_API_KEY`, `SYSTEM1_EXCHANGE_API_SECRET`) or a secrets provider. Add a `.env.example`; never commit a populated `.env`.

### 5.7 Documentation

- This file (`docs/SPRINTS.md`) is the sprint guide.
- Each sprint produces `docs/reports/sprint-NN.md` with the spec §22 report contents.
- CLI commands are documented in `--help` text and mirrored in `docs/CLI.md` as they land.
- API contracts are documented in OpenAPI (Sprint 14).

---

## 6. Sprint reports

Template for `docs/reports/sprint-NN.md`:

```markdown
# Sprint NN — <title>

**Date:** YYYY-MM-DD
**Spec phase:** §21 Phase N
**Status:** Complete | Partial | Blocked

## Files created or modified
- `path/to/file.py` — what it does

## Architectural decisions
- Decision, rationale, and what it constrains

## Implemented functionality
- User-visible behaviour delivered

## Test results
- `pytest -q` → N passed, M failed, K skipped
- Manual verification performed

## Known limitations
- What is explicitly not working or not covered

## Remaining tasks
- Carried into the next sprint
```

---

## 7. Immediate next actions

Development starts with **Sprint 1**:

1. Create `pyproject.toml` with the `s1` console script and the dependency set.
2. Create `src/system1/` package skeleton: `core/` (enums, types, exceptions, events, settings, logging), `cli/app.py`, `services/container.py`.
3. Create `config/default.yaml`, `config/development.yaml`, `config/production.yaml` per spec §15.
4. Implement `s1 config show` / `s1 config validate` with secret redaction and env overrides.
5. Add the import-boundary test (no CLI imports from `system1.core`).
6. Write `docs/reports/sprint-01.md`.

Then proceed to Sprint 2 (persistence) and Sprint 3 (Bybit REST adapter).

---

## 8. Open decisions

| # | Decision | Recommendation | Status |
| --- | --- | --- | --- |
| 1 | Python version | Target `>=3.11` (current venv) while noting spec's 3.12+ | To confirm |
| 2 | Package layout | `src/system1/` per spec §17, with `trader_s1/` retained as the model implementation | Proposed |
| 3 | Historical storage format | Parquet primary (spec §8.4), SQLite fallback; DB stores metadata + candle refs | Proposed |
| 4 | Model versioning scheme | Semver for model, `major.minor` for feature schema; mismatch = hard error | Proposed |
| 5 | Live-mode confirmation phrase | Require an exact phrase (e.g. `ENABLE LIVE TRADING`) rather than a boolean flag | Proposed |
| 6 | Frontend stack | Not yet selected — decided at Sprint 14, informed by API payload shapes | Deferred |
| 7 | Order book depth / funding features | Optional per spec §4.2; funding accrual scheduled for Sprint 18 | Deferred → Sprint 18 |
| 8 | Feature-schema definition format | YAML in `config/feature_schemas/`, `FEATURE_VERSION` derived from content hash (Sprint 17) | Proposed |
| 9 | Teacher credentials | `SYSTEM1_TEACHER__API_KEY` via platform settings; legacy `TYPESAFE_API_KEY` kept as compatible fallback (Sprint 17) | Proposed |
| 10 | Shipped-artifact bias policy | `directional_logit_bias = 0.0` in any artifact shipped to other users; operator artifacts keep their fitted value with a provenance banner (Sprint 16) | Proposed |
| 11 | Cold-start gate behaviour | Gates-only inference (isotonic disabled) until the user's own ledger qualifies for calibration (Sprint 16) | Proposed |
| 12 | Repo slimming | ~100 MB of runtime data was untracked (commit `cc5c10d`); history rewrite (`git filter-repo` + force-push) only if clone size matters — breaks existing clones | Deferred |
