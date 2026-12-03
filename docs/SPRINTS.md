# System 1 Trading Platform — Sprint Guide

**Source of truth:** [`docs/TRADER_ENG_SPEC.md`](TRADER_ENG_SPEC.md)
**Status:** Active development guide. This file is the contract between the spec and the code.
**Last updated:** 2026-12-01
**Progress:** Sprints 1–13 complete — see [`docs/reports/sprint-01.md`](reports/sprint-01.md), [`docs/reports/sprint-02-to-06.md`](reports/sprint-02-to-06.md), and [`docs/reports/sprint-13.md`](reports/sprint-13.md). Next: Sprint 14 (REST API + frontend).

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
|-- exchange/       # base.py (adapter ABC), bybit.py, websocket.py, ccxt_client.py, reconciler.py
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
s1 model inspect       --model system1-v1
s1 model evaluate      --model system1-v1 --symbol BTC/USDT:USDT --timeframe 15m [--offline]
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
s1 model evaluate    --model system1-v1 --split holdout
s1 model list
s1 model activate    --model system1-v1
s1 model deactivate  --model system1-v1
s1 model rollback    --model system1-v1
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
s1 backtest run      --model system1-v1 --symbol BTC/USDT:USDT --timeframe 15m \
                      --start 2025-01-01 --end 2026-01-01 --stake 100 --leverage 1
s1 backtest matrix   --model system1-v1 --symbol BTC/USDT:USDT \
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

## 4. Command reference

The canonical CLI surface. `s1 <group> --help` must match this table at all times.

| Group | Commands |
| --- | --- |
| `exchange` | `connect`, `status`, `balance`, `markets`, `positions`, `ticker`, `reconcile` |
| `data` | `download`, `update`, `status`, `inspect`, `validate` |
| `model` | `train`, `evaluate`, `list`, `inspect`, `activate`, `deactivate`, `rollback` |
| `trade` | `start`, `stop`, `status`, `decisions`, `open`, `close`, `list` |
| `order` | `submit`, `cancel`, `status`, `list` |
| `backtest` | `run`, `matrix`, `compare`, `report` |
| `portfolio` | `status`, `equity`, `exposure`, `performance` |
| `risk` | `status`, `configure`, `halt`, `resume` |
| `config` | `show`, `validate` |
| `db` | `init`, `upgrade`, `status` |
| `stream` | `run`, `status` |
| `api` | `serve` |

Plus one root-level command: `s1 status` — the operational dashboard (spec §19 layout), introduced in Sprint 13.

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
| 7 | Order book depth / funding features | Optional per spec §4.2; enable after the core path is proven | Deferred |
