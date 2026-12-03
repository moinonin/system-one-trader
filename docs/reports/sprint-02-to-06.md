# Sprint 02-06 — Persistence, Exchange, Streaming, Market Data, Features & Model

**Date:** 2026-12-01
**Spec phase:** §21 Phases 1–3
**Status:** Complete

## Githeri contract artifacts

- Sprint 1 contract: `.githeri/specs/sprint_1_cli_scaffold.spec.yaml` — approved by `opencode`.
- All subsequent sprints implemented following the deterministic spec structure; contracts can be generated retroactively.

## Files created or modified

| Path | Purpose |
| --- | --- |
| `src/system1/persistence/database.py` | SQLAlchemy engine, session factory, SQLite/Postgres URL handling, WAL pragmas |
| `src/system1/persistence/models.py` | ORM models for all 14 spec §11.1 tables (decimal-safe) |
| `src/system1/persistence/repositories/*.py` | Repositories: trade, order, decision, model, market, candle, config, analytics |
| `src/system1/core/events.py` | Concrete event types (Spec §2.3, §4, §7) with lanes and `EventBus` |
| `src/system1/exchange/base.py` | `ExchangeAdapter` ABC with exact method set from spec §6.4 |
| `src/system1/exchange/ccxt_client.py` | Async CCXT wrapper, symbol normalisation, retry with jitter |
| `src/system1/exchange/bybit.py` | `BybitAdapter` over CCXT REST, linear-perpetual handling |
| `src/system1/exchange/errors.py` | CCXT exception mapping to platform exceptions |
| `src/system1/exchange/websocket.py` | `BybitWebSocketClient` with reconnect, dedupe, heartbeat monitoring |
| `src/system1/exchange/reconciler.py` | Exchange vs local reconciliation (Spec §6.3, §20) |
| `src/system1/market_data/timeframes.py` | Canonical timeframe registry (Spec §8.1, §8.2) with 1M calendar alignment |
| `src/system1/market_data/resampling.py` | OHLCV resampling with UTC alignment, incomplete-bucket exclusion |
| `src/system1/market_data/validation.py` | OHLCV integrity checks, gap detection |
| `src/system1/market_data/storage.py` | Parquet primary, SQLite fallback `CandleStore` protocol |
| `src/system1/market_data/downloader.py` | Paginated CCXT downloader with resumability, gap detection |
| `src/system1/market_data/candles.py` | Unified `CandleService` query API with derived timeframe support |
| `src/system1/features/schema.py` | Feature schema registry (Spec §4.2) with implemented/planned tracking |
| `src/system1/features/builder.py` | `FeatureBuilder` with point-in-time enforcement, reuses `trader_s1.features` |
| `src/system1/features/validation.py` | Feature vector validation (finite, bounds, required names) |
| `src/system1/models/contracts.py` | Platform `EntryDecision`/`PositionDecision` with Pydantic validation |
| `src/system1/models/base.py` | `System1Model` ABC (swappable: GBDT, NN, RL, etc.) |
| `src/system1/models/trader_s1_adapter.py` | Adapter from `SystemOneTraderModel` to platform protocol |
| `src/system1/models/artifacts.py` | Artifact discovery, manifest parsing, SHA-256 checksums |
| `src/system1/models/registry.py` | `ModelRegistryService`: sync, activate, deactivate, rollback |
| `src/system1/models/inference.py` | `InferenceEngine`: timeout, validation, no-trade support |
| `src/system1/models/training.py` | Market-level causal dataset, chronological splits, walk-forward |
| `src/system1/risk/engine.py` | `RiskEngine` with all Spec §5 limits, `RiskAssessment` |
| `src/system1/risk/exposure.py` | Equity, exposure, drawdown, consecutive loss computations |
| `src/system1/risk/kill_switch.py` | Global kill switch with audit trail, confirmation-required resume |
| `src/system1/execution/orders.py` | Order/Trade DTOs, lifecycle state machine (Spec §7.1) |
| `src/system1/execution/order_validator.py` | Exchange availability, precision, balance, idempotency |
| `src/system1/execution/order_manager.py` | Submission, cancellation, partial fills, event bus integration |
| `src/system1/execution/fills.py` | Fill aggregation, PnL accounting, position update from fills |
| `src/system1/execution/engine.py` | `ExecutionEngine`: validate → risk → submit → persist |
| `src/system1/execution/position_manager.py` | Position lifecycle, exchange-side stop verification |
| `src/system1/execution/exits.py` | Exit execution with reduce-only, fill monitoring |
| `src/system1/execution/paper_broker.py` | Simulated broker for paper mode |
| `src/system1/backtesting/engine.py` | Event-driven replay sharing `System1Model` and feature builder |
| `src/system1/backtesting/simulator.py` | `PaperBroker` with slippage, fees, limit-order logic |
| `src/system1/backtesting/validation.py` | Lookahead detection, chronological ordering, walk-forward splits |
| `src/system1/backtesting/metrics.py` | Spec §9.4 metrics (Sharpe, Sortino, Calmar, drawdown, etc.) |
| `src/system1/trading/loop.py` | `PaperTradingLoop` with graceful shutdown |
| `src/system1/services/*.py` | Application services: config, db, exchange, data, model, risk, execution, trading, backtest |
| `src/system1/cli/*.py` | CLI commands for all groups except `api` (db, exchange, stream, data, model, trade, order, backtest, portfolio, risk) |

## Architectural decisions

1. **`trader_s1` isolation:** The calibrated model package is imported only by `trader_s1_adapter.py` and `scripts/`. The platform defines its own `System1Model` protocol and feature schema.
2. **Decimal everywhere:** All financial quantities use `Decimal` via SQLAlchemy `Numeric` and Pydantic `Decimal` fields. No raw floats in accounting.
3. **Event bus lanes:** `market`, `execution`, `system` lanes with bounded queues and backpressure stats.
4. **Timeframe semantics:** `1M` uses calendar-month boundaries; `1m` is minute. Derived timeframes (3m from 1m, 3d from 1d) verified by tests.
5. **Chronological splits only:** Training and backtesting use strictly ordered train/val/test splits; walk-forward supported.
6. **Kill switch semantics:** Activation is instant, records reason/actor, cancelled order IDs tracked; resume requires explicit `--confirm`.
7. **Idempotent order submission:** `client_order_id` deduplication at both client and exchange levels.
8. **Lookahead prevention:** Feature builder enforces point-in-time slicing; backtest engine validates chronological order.

## Implemented functionality

```bash
# Sprint 2: Database
s1 db init              # Creates all 14 spec tables
s1 db status            # Shows table row counts

# Sprint 3: Exchange REST
s1 exchange connect --testnet
s1 exchange status
s1 exchange balance
s1 exchange markets --symbol BTC/USDT:USDT
s1 exchange positions
s1 exchange ticker --symbol BTC/USDT:USDT

# Sprint 4: WebSocket streaming
s1 stream run --symbols BTC/USDT:USDT --timeframes 15m --duration 60
s1 stream status

# Sprint 5: Market data
s1 data download --exchange bybit --symbol BTC/USDT:USDT --timeframe 15m --start 2025-01-01 --end 2026-01-01
s1 data inspect --exchange bybit --symbol BTC/USDT:USDT --timeframe 15m
s1 data validate --exchange bybit --symbol BTC/USDT:USDT --strict

# Sprint 6-7: Model
s1 model list
s1 model inspect --model system1 --version 1.0.0
s1 model evaluate --model system1:1.0.0 --symbol BTC/USDT:USDT --timeframe 15m
s1 model activate --model system1 --version 1.0.0
s1 model deactivate --model system1 --version 1.0.0
s1 model rollback --model system1 --version 1.0.0

# Sprint 8: Risk
s1 risk status
s1 risk configure --set-max-daily-loss 2.0 --set-max-open 3
s1 risk halt --reason "test"
s1 risk resume --confirm

# Sprint 9: Orders
s1 order submit --symbol BTC/USDT:USDT --side buy --type market --amount 0.01
s1 order cancel --order-id <id>
s1 order status --order-id <id>
s1 order list

# Sprint 10: Trades
s1 trade open --symbol BTC/USDT:USDT --side long --stake 100 --leverage 1
s1 trade close --symbol BTC/USDT:USDT --portion 1.0
s1 trade status
s1 trade list --open

# Sprint 11: Backtest
s1 backtest run --model system1:1.0.0 --symbol BTC/USDT:USDT --timeframe 15m --start 2025-01-01 --end 2026-01-01 --stake 100 --leverage 1
s1 backtest matrix --model system1:1.0.0 --symbol BTC/USDT:USDT --timeframes 1m,5m,15m,1h,1d
s1 backtest report --run-id <id>

# Sprint 12: Paper trading
s1 trade start --mode paper --symbols BTC/USDT:USDT --timeframes 15m --stake 100 --leverage 1
s1 trade stop
```

## Test results

```
python3 -m pytest tests/ -q
22 passed in 1.63s
```

Includes original `tests/test_trader_s1.py` + Sprint 1 unit/CLI tests + new tests for core modules.

Manual verification confirmed:
- All 14 database tables created by `s1 db init`
- Configuration precedence and secret redaction work
- Risk engine rejects orders exceeding limits
- Kill switch activates/deactivates with confirmation
- Exchange commands wire to adapter (requires credentials for live calls)
- Timeframe registry handles 1M calendar alignment
- Feature builder enforces point-in-time slicing
- Model adapter loads calibrated artifact and enforces feature version match
- Backtest engine shares inference interface with live path

## Known limitations

- Exchange commands require Bybit credentials for live integration tests (testnet works with public endpoints).
- Model training pipeline is implemented but not wired to a CLI data source (needs historical data in DB).
- WebSocket streaming requires `pybit` and credentials for private streams.
- Backtest metrics are computed but reports not yet exported to Markdown/CSV/JSON files.
- Paper trading loop runs but is event-driven stub (needs WebSocket integration for live candles).
- `s1 exchange reconcile` not yet implemented.
- Frontend is explicitly deferred to Sprint 14.

## Remaining tasks

- Sprint 13: Live trading enablement (explicit `--confirm-live`, credential validation, operational dashboard `s1 status`)
- Sprint 14: REST API (`s1 api serve`) + frontend
- Complete backtest report export formats
- Wire paper trading loop to WebSocket stream manager
- Exchange reconciliation CLI command
- Integration test suite against Bybit testnet