The specification should establish a CLI-first trading platform with a clear separation between the System 1 decision engine, market-data infrastructure, execution engine, persistence layer and exchange adapters.

One architectural decision is particularly important: **the System 1 model must own trading decisions, while the execution engine owns order execution and exchange-state reconciliation.** The model should never directly manipulate exchange orders or bypass risk controls.

I would also design the application around an API-ready service architecture from the beginning. This means the CLI is the first interface, but the underlying capabilities can later support a web frontend without rewriting the trading engine.

The initial exchange integration will target Bybit, using WebSocket streams for real-time operation and CCXT REST for order management, historical data, recovery and reconciliation.



Technical specification

CLI-first

Python



# System 1 Trading Platform

## CLI-First Algorithmic Trading, Execution, Backtesting and Market Data Infrastructure

**Project type:** Algorithmic trading platform\
**Initial interface:** Command-line interface (CLI)\
**Initial exchange:** Bybit\
**Primary language:** Python 3.12+\
**Architecture:** Modular, event-driven, API-ready\
**Primary decision engine:** System 1 predictive model\
**Database:** SQLite initially, PostgreSQL-compatible architecture\
**Exchange connectivity:** WebSocket streaming + CCXT REST\
**Initial market:** Bybit linear perpetual contracts, configurable for spot\
**Default leverage:** 1x\
**Initial operating mode:** Dry-run / paper trading, with explicitly enabled live trading

---

# 1. Project Vision

Develop a modular algorithmic trading application whose central decision-making component is a System 1 model.

The application must observe market conditions, identify trading opportunities, make rapid decisions and execute trades autonomously through an exchange connection.

System 1 should operate as a fast, low-latency decision engine. It should not require extensive deliberative reasoning during normal trading operations.

The application must support the complete trading lifecycle:

1. Connect to an exchange.
2. Subscribe to live market data.
3. Download historical market data.
4. Construct predictive features.
5. Evaluate market conditions using System 1.
6. Generate trading decisions.
7. Validate decisions against risk constraints.
8. Submit exchange orders.
9. Persist orders, trades and execution events.
10. Monitor open positions.
11. Exit positions when System 1 issues an appropriate exit decision.
12. Reconcile local records against exchange records.
13. Measure trading performance.

The first release must be a fully functional CLI application.

However, its internal architecture must anticipate a future web frontend. All important operations must therefore be exposed through well-defined application services and versioned API contracts.

**The CLI must be an interface to the trading platform, not the location where trading logic is implemented.**

---

# 2. Architectural Principles

The following principles are mandatory.

## 2.1 System 1 is the central decision engine

System 1 is responsible for:

- Market-state interpretation.
- Entry decisions.
- Direction selection.
- Trade profitability estimation.
- Exit decisions.
- Position management recommendations.
- Confidence estimation.

It must produce decisions through a deterministic, versioned interface.

The application must support different model implementations without changing the execution engine.

Initial model candidates include:

- LightGBM.
- XGBoost.
- Scikit-learn models.
- Compact neural networks.
- Distilled neural models.
- Reinforcement learning policies, when supported by a properly defined policy interface.

The initial implementation should prioritize a reliable, measurable baseline rather than introducing unnecessary model complexity.

## 2.2 Separation of concerns

Separate the following components:

1. Exchange connectivity.
2. Market data collection.
3. Feature engineering.
4. System 1 inference.
5. Risk management.
6. Order execution.
7. Position management.
8. Persistence.
9. Backtesting.
10. Performance analytics.
11. CLI.
12. Future HTTP API.

No component should directly depend on CLI commands.

## 2.3 Event-driven architecture

The application must react to events rather than rely exclusively on periodic database queries.

Examples:

- Candle closed.
- Market price updated.
- Order submitted.
- Order partially filled.
- Order filled.
- Position opened.
- Position updated.
- System 1 decision generated.
- Exit condition triggered.
- Position closed.
- Exchange connection lost.
- Exchange state reconciled.

Events must be persisted where they affect trading state or auditability.

## 2.4 Exchange independence

Bybit is the initial exchange implementation.

However, exchange-specific logic must remain behind an exchange adapter interface.

Future exchange integrations should not require modifications to:

- System 1.
- Feature engineering.
- Backtesting.
- Risk management.
- CLI business logic.

---

# 3. High-Level Architecture

Implement the following logical architecture.

```
                    SYSTEM 1 TRADING PLATFORM
                              |
             +----------------+----------------+
             |                                 |
        CLI INTERFACE                    FUTURE REST API
             |                                 |
             +----------------+----------------+
                              |
                       APPLICATION CORE
                              |
          +-------------------+-------------------+
          |                   |                   |
     Market Data          System 1           Execution
      Service             Engine              Service
          |                   |                   |
     WebSocket           Feature Store        Risk Engine
     CCXT REST           Model Registry       Order Manager
          |                   |                   |
          +-------------------+-------------------+
                              |
                       PERSISTENCE LAYER
                              |
              +---------------+---------------+
              |               |               |
          Market Data       Trading         Analytics
          Database         Database         Database
              |
         Backtesting
```

The architecture must be modular, testable and suitable for both synchronous CLI execution and asynchronous live trading.

Use asynchronous Python where appropriate, particularly for exchange connectivity and event processing.

---

# 4. System 1 Decision Engine

This is the most important component of the application.

## 4.1 Responsibilities

System 1 must process a structured representation of the current market and trading state.

It must generate decisions without performing expensive deliberative reasoning at inference time.

The model must support two primary decision contexts.

### A. Entry evaluation

Evaluate whether a new position should be opened.

Possible actions:

- `GO_LONG`
- `GO_SHORT`
- `DO_NOTHING`

### B. Position management

Evaluate an existing position.

Possible actions:

- `HOLD`
- `EXIT`
- `REDUCE_POSITION`
- `INCREASE_POSITION`

The execution engine must independently validate all resulting actions.

## 4.2 Input feature contract

The model should receive a structured feature vector.

### A. Market features

These features must be generated from historical and current market observations.

- Trading pair.
- Exchange.
- Trading timeframe.
- Current price.
- OHLCV data.
- Returns.
- Price momentum.
- Volatility.
- Volume.
- Volume changes.
- Trend indicators.
- Momentum indicators.
- Market regime.
- Market-relative performance.
- Optional order-book features.
- Optional funding-rate features.

The feature pipeline must be configurable.

Do not hardcode a single indicator set.

### B. Trading context

Use the existing trading database concepts as the initial source of operational context.

Relevant fields:

| Feature      | Original field        |
| ------------ | --------------------- |
| Exchange     | `trades.exchange`     |
| Pair         | `trades.pair`         |
| Strategy     | `trades.strategy`     |
| Timeframe    | `trades.timeframe`    |
| Direction    | `trades.is_short`     |
| Entry price  | `trades.open_rate`    |
| Stake        | `trades.stake_amount` |
| Leverage     | `trades.leverage`     |
| Entry tag    | `trades.enter_tag`    |
| Trading mode | `trades.trading_mode` |

For entry decisions, fields that only become known after opening a position must not be used.

For position management, additional features may include:

- Current position size.
- Average entry price.
- Current unrealized profit.
- Current stop-loss.
- Trailing-stop state.
- Maximum favourable excursion.
- Maximum adverse excursion.
- Elapsed position duration.
- Funding fees.
- Accumulated trading fees.
- Order execution status.

### C. Historical performance features

Where sufficient history exists, calculate:

- Strategy win rate.
- Pair-specific performance.
- Direction-specific performance.
- Average return.
- Historical volatility.
- Profit factor.
- Recent drawdown.
- Consecutive losses.
- Recent trading frequency.
- Performance by market regime.

Historical performance features must use only information available at the prediction timestamp.

### D. Order execution features

Use available order information:

- Order type.
- Order side.
- Requested price.
- Average execution price.
- Filled quantity.
- Remaining quantity.
- Execution delay.
- Partial-fill status.
- Estimated transaction cost.

These features should be available to the position-management and execution-quality models where appropriate.

## 4.3 Model output contract

System 1 must return a structured prediction.

Example:

```
{
  "decision_id": "uuid",
  "timestamp": "2026-12-01T12:00:00Z",
  "symbol": "BTC/USDT:USDT",
  "timeframe": "15m",
  "action": "GO_LONG",
  "confidence": 0.82,
  "probability_profitable": 0.78,
  "expected_return": 0.0042,
  "estimated_risk": 0.0018,
  "recommended_stake": 100.0,
  "recommended_leverage": 1.0,
  "recommended_stop_loss": 0.015,
  "recommended_take_profit": 0.025,
  "entry_range_pct": 0.0031,
  "model_name": "system1",
  "model_version": "1.0.0",
  "feature_version": "1.0.0",
  "reason_codes": [
    "POSITIVE_MOMENTUM",
    "FAVOURABLE_VOLATILITY",
    "HIGH_MODEL_CONFIDENCE"
  ]
}
```

The numerical values are illustrative.

`entry_range_pct` is a point-in-time diagnostic: `(high - low) / open` of the
last closed candle at the decision timestamp. It must be derived from closed
candles only — never from whole-hold excursion fields such as the trade
ledger's `max_rate`/`min_rate`, which are only knowable after a position
closes and constitute lookahead leakage when used as entry features.

The model must also support a position-management output:

```
{
  "decision_id": "uuid",
  "trade_id": "uuid",
  "action": "HOLD",
  "confidence": 0.91,
  "expected_remaining_return": 0.006,
  "recommended_stop_loss": 0.012,
  "recommended_take_profit": 0.025,
  "reason_codes": [
    "TREND_REMAINS_VALID",
    "RISK_WITHIN_LIMITS"
  ]
}
```

### Output validation

Every prediction must be checked for:

- Valid action.
- Valid numerical ranges.
- Finite floating-point values.
- Valid symbol.
- Correct model version.
- Correct feature version.
- Valid position context.
- Valid timestamp.

Invalid predictions must never reach the order submission layer.

## 4.4 Model inference requirements

The inference engine must:

- Load model artifacts independently of the trading engine.
- Support model versioning.
- Support CPU inference.
- Avoid unnecessary GPU dependencies.
- Measure inference latency.
- Persist decisions.
- Support configurable confidence thresholds.
- Support a no-trade outcome.
- Handle missing or invalid features safely.

Do not retrain the live model automatically during normal trading.

Model training and deployment must be separate operations.

---

# 5. Risk Management Engine

Risk management must operate independently of System 1.

A model prediction is not an authorization to trade.

Implement a configurable risk engine.

Required controls:

- Maximum open positions.
- Maximum stake per trade.
- Maximum total exposure.
- Maximum leverage.
- Maximum daily loss.
- Maximum drawdown.
- Maximum consecutive losses.
- Maximum exposure per trading pair.
- Minimum confidence threshold.
- Minimum expected return.
- Minimum expected reward-to-risk ratio.
- Minimum available balance.
- Liquidation-distance protection.
- Maximum order size.
- Emergency trading halt.

All limits must be configurable.

The risk engine must be capable of rejecting a valid System 1 decision.

Implement a global kill switch.

When activated:

1. Stop generating new orders.
2. Cancel eligible outstanding orders.
3. Preserve existing positions unless an explicitly configured emergency liquidation policy is activated.
4. Record the event.
5. Require explicit operator authorization to resume trading.

Live trading must require explicit configuration.

Dry-run must be the default mode.

---

# 6. Bybit Exchange Integration

Implement Bybit as the initial exchange.

Hyperliquid is the second implemented adapter (`exchange/hyperliquid.py`,
selected by `exchange/factory.py::build_adapter` from `exchange.name`). It
shares the CCXT method surface with the Bybit adapter but signs with EVM
wallet credentials — `exchange.wallet_address` + `exchange.private_key`
(`apiKey`/`secret` are unused) — and routes vault trading through
`exchange.ccxt_config.options.vaultAddress`. Profile:
`config/hyperliquid.yaml` (`SYSTEM1_ENVIRONMENT=hyperliquid`).

Use:

- Official Bybit WebSocket connectivity for streaming.
- CCXT for REST-based exchange operations.
- Bybit-specific adapter functionality where CCXT does not expose necessary exchange features.

## 6.1 Connection architecture

WebSocket is the primary real-time data transport.

CCXT REST provides:

- Market metadata.
- Historical OHLCV.
- Balance retrieval.
- Position retrieval.
- Order submission.
- Order cancellation.
- Order status retrieval.
- Trade history.
- Reconciliation.
- Recovery after connection interruptions.

Do not assume ordinary CCXT supports WebSocket subscriptions. Keep WebSocket streaming and CCXT REST as distinct adapters.

CCXT Pro may be considered later, but it is not required for the initial implementation.

## 6.2 WebSocket streams

Support the following streams:

- Public ticker.
- Public kline/candlestick.
- Public trades.
- Order book.
- Private order updates.
- Private execution updates.
- Private position updates.
- Private wallet updates.

Subscriptions must be configurable by symbol and timeframe.

Implement:

- Automatic reconnection.
- Heartbeats.
- Connection health monitoring.
- Subscription restoration.
- Duplicate event detection.
- Message validation.
- Exchange timestamp handling.
- Local receive timestamps.
- Out-of-order event protection.

## 6.3 REST backup and reconciliation

If WebSocket connectivity is interrupted:

1. Mark the stream as degraded.
2. Attempt reconnection.
3. Use CCXT REST polling to retrieve current orders, positions and balances.
4. Reconcile local state against exchange state.
5. Recover missed market candles where possible.
6. Resume normal operation only after state consistency is established.

Never submit duplicate orders simply because a WebSocket acknowledgement was missed.

Use client-generated order identifiers and idempotency controls.

## 6.4 Exchange capabilities

Implement the following adapter interface:

```
class ExchangeAdapter:

    async def connect(self): ...

    async def disconnect(self): ...

    async def get_markets(self): ...

    async def get_balance(self): ...

    async def get_positions(self): ...

    async def get_ticker(self, symbol): ...

    async def get_ohlcv(
        self,
        symbol,
        timeframe,
        since=None,
        limit=None
    ): ...

    async def create_order(self, request): ...

    async def cancel_order(self, order_id, symbol): ...

    async def get_order(self, order_id, symbol): ...

    async def get_open_orders(self, symbol=None): ...

    async def get_my_trades(self, symbol=None): ...

    async def close_position(self, symbol, side=None): ...

    async def set_leverage(self, symbol, leverage): ...
```

Exchange-specific capabilities must be implemented and validated against Bybit.

Do not silently simulate unsupported operations.

---

# 7. Order Management

Order management must be implemented as an independent service.

## 7.1 Order lifecycle

Support:

```
CREATED
   |
VALIDATED
   |
SUBMITTED
   |
ACKNOWLEDGED
   |
PARTIALLY_FILLED
   |
FILLED
```

Alternative terminal states:

```
CANCELLED
REJECTED
EXPIRED
FAILED
```

The application must distinguish between an order and a trade.

One trade may contain multiple orders.

Partial fills must update the position's actual quantity and average execution price.

## 7.2 Order submission

Support:

- Market orders.
- Limit orders.
- Conditional orders where supported.
- Stop-loss orders.
- Take-profit orders.
- Reduce-only orders.
- Position-closing orders.

The execution service must:

1. Receive an approved trading instruction.
2. Validate exchange availability.
3. Validate symbol precision.
4. Validate minimum order size.
5. Validate available balance.
6. Apply configured risk constraints.
7. Generate an idempotency identifier.
8. Submit the order.
9. Persist the response.
10. Monitor subsequent execution events.

## 7.3 Position management

Monitor every open position.

On each relevant market event:

1. Update the market state.
2. Reconstruct the current feature vector.
3. Invoke System 1.
4. Validate its decision.
5. Apply risk controls.
6. Execute an approved action.
7. Persist the resulting event.

The position must also be protected by exchange-side stop-loss orders where supported.

Do not depend exclusively on the application remaining connected to protect an open position.

## 7.4 Exit decisions

System 1 must be able to issue an exit instruction.

The execution engine must then:

- Identify the actual open position.
- Determine the correct closing side.
- Determine the actual remaining quantity.
- Use reduce-only execution where appropriate.
- Submit the closing order.
- Monitor fills.
- Update the local position.
- Record realized profit and fees.
- Mark the trade closed when the exchange confirms closure.

Never mark a position closed merely because an exit order was submitted.

---

# 8. Historical Market Data Infrastructure

The application must download, store and retrieve historical market data.

## 8.1 Supported timeframes

Support the following standard timeframes:

| Category | Timeframes              |
| -------- | ----------------------- |
| Minutes  | 1m, 3m, 5m, 15m, 30m    |
| Hours    | 1h, 2h, 4h, 6h, 8h, 12h |
| Days     | 1d, 3d                  |
| Weeks    | 1w                      |
| Months   | 1M                      |

Design the timeframe engine to support additional intervals later.

## 8.2 Native and derived timeframes

Use native Bybit intervals whenever available.

For unsupported intervals, construct candles by resampling lower-resolution candles.

Examples:

- 3m from 1m.
- 3d from 1d.

Monthly candles must use calendar-month boundaries, not an arbitrary fixed number of days.

Resampling must:

- Preserve chronological ordering.
- Use UTC timestamps internally.
- Align candle boundaries correctly.
- Avoid incomplete candles in completed-candle backtests.
- Preserve OHLCV aggregation semantics.

Aggregation:

```
Open   = first open
High   = maximum high
Low    = minimum low
Close  = final close
Volume = sum of volume
```

Do not resample a timeframe from a source timeframe that cannot accurately represent its boundaries.

## 8.3 Historical download

Implement a historical data downloader using CCXT.

It must:

- Support multiple symbols.
- Support all supported timeframes.
- Support start and end dates.
- Paginate API requests.
- Respect exchange rate limits.
- Detect missing candles.
- Avoid duplicate records.
- Resume interrupted downloads.
- Validate OHLCV integrity.
- Store download metadata.

Example:

```
s1 data download \
    --exchange bybit \
    --symbol BTC/USDT:USDT \
    --timeframe 1m \
    --start 2025-01-01 \
    --end 2026-01-01
```

Support batch downloads:

```
s1 data download \
    --symbols BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT \
    --timeframes 1m,5m,15m,1h,1d
```

## 8.4 Data storage

Store market data separately from trading records.

Initially use SQLite or Parquet for local historical data.

Use Parquet for large OHLCV datasets where practical.

The data layer must support future PostgreSQL integration.

---

# 9. Backtesting Engine

Implement a backtesting engine that uses the same System 1 inference interface as live trading.

The purpose is to evaluate the model under historically realistic trading conditions.

## 9.1 Backtest capabilities

Support:

- Multiple symbols.
- Multiple timeframes.
- Long positions.
- Short positions.
- Configurable leverage.
- Configurable stake.
- Position sizing.
- Multiple simultaneous positions.
- Entry decisions.
- Exit decisions.
- Stop-loss.
- Take-profit.
- Trailing stops.
- Trading fees.
- Slippage.
- Funding costs.
- Partial fills where supported by the simulation model.

## 9.2 Execution simulation

The backtester must not assume every order executes at the candle closing price.

Implement configurable execution assumptions.

At minimum:

- Market-order slippage.
- Limit-order fill rules.
- Exchange trading fees.
- Funding-rate costs for perpetual contracts.
- Order execution delays where configured.

Where only OHLCV data is available, document the limitations of intrabar execution simulation.

If stop-loss and take-profit are both touched within the same candle and their sequence cannot be established, use a conservative execution assumption.

## 9.3 Avoid lookahead bias

This is mandatory.

The backtester must:

- Use only data available at the decision timestamp.
- Prevent future candle information from entering features.
- Avoid training on test-period outcomes.
- Preserve chronological evaluation.
- Separate model training and testing periods.
- Account for incomplete candles.
- Avoid overlapping train/test leakage.

Use walk-forward validation.

Example:

```
Training:    January - June
Validation:  July
Testing:     August

Training:    February - July
Validation:  August
Testing:     September
```

## 9.4 Backtest metrics

Calculate:

- Net profit.
- Gross profit.
- Total fees.
- Funding costs.
- Win rate.
- Profit factor.
- Sharpe ratio.
- Sortino ratio.
- Calmar ratio.
- Maximum drawdown.
- Average trade return.
- Average winning trade.
- Average losing trade.
- Expectancy.
- Number of trades.
- Average holding period.
- Consecutive wins.
- Consecutive losses.
- Long performance.
- Short performance.
- Equity curve.

Results must be exportable to JSON, CSV and Markdown.

## 9.5 Backtest commands

Prerequisites: the model must be registered (`s1 model list` — the shipped
artifact is `trader-s1`) and the candles must be in the store:

```
s1 data download --symbol BTC/USDT:USDT --timeframe 15m \
    --start 2025-01-01 --end 2026-01-01
```

Run a backtest:

```
s1 backtest run \
    --model trader-s1 \
    --symbol BTC/USDT:USDT \
    --timeframe 15m \
    --start 2025-01-01 \
    --end 2026-01-01 \
    --stake 100 \
    --leverage 1
```

### 9.5.1 Replay reconciliation and forecasting (Sprint 20)

The backtester is developed **backwards**: it must first reproduce recorded
history, then forecast.

- **Shared accounting** — fill prices, per-leg fees, and net PnL come from
  `src/system1/execution/accounting.py`, consumed by the trading loop, the
  paper brokers, and the replay engine. The simulator mirrors the trader by
  construction.
- **Tier A — reconciliation:** `s1 backtest reconcile --ledger <sqlite>
  [--tolerance 0.01]` replays *recorded fills only* (entry/exit prices,
  quantity, fees, funding — never whole-hold excursions) and requires the
  ledger's net total PnL to regenerate within tolerance. Ledger adapters:
  platform (`data/system1.db`) and Freqtrade-format (`tradesv3*.sqlite`),
  opened read-only. Foreign ledgers' fee deltas surface as cost-model
  calibration, not failures.
- **Tier B — forecasting:** `s1 backtest forecast --symbols ... --timeframe
  ... --start ... --end ... [--funding-rate ...] [--report out.md]` replays
  historical candles multi-symbol (one shared balance, per-symbol SL/TP
  isolation, the loop's risk gates) and reports net PnL with a bootstrap CI,
  cost breakdown, and the mandatory in-sample caveat. Forecasts are never
  held-out results.

Multiple timeframes:

```
s1 backtest matrix \
    --model trader-s1 \
    --symbol BTC/USDT:USDT \
    --timeframes 1m,3m,5m,15m,30m,1h,4h,1d,3d,1M \
    --start 2025-01-01 \
    --end 2026-01-01
```

The matrix command must produce comparable reports for each timeframe.

---

# 10. Training and Model Management

The application must distinguish model training from model inference.

## 10.1 Training pipeline

Implement:

1. Historical data extraction.
2. Feature construction.
3. Target generation.
4. Dataset validation.
5. Chronological train/test splitting.
6. Model training.
7. Hyperparameter optimisation where justified.
8. Model evaluation.
9. Model artifact persistence.
10. Model registration.

## 10.2 Initial training target

Begin with trade outcome prediction.

```
target = (
    net_trade_profit > 0
).astype(int)
```

Use historical trades to establish an initial model.

However, distinguish between two different training datasets:

**Trade-level dataset**

Uses completed trade records to learn historical profitability patterns.

**Market-level dataset**

Uses market observations at each historical decision timestamp to learn prospective market behaviour.

The market-level dataset is required for a properly generalisable entry prediction system.

Do not assume that trade-level profitability classification alone produces a complete market prediction model.

## 10.3 Model registry

Store:

- Model name.
- Model version.
- Training timestamp.
- Feature schema version.
- Training dataset reference.
- Training period.
- Evaluation metrics.
- Artifact location.
- Deployment status.

Support model rollback.

A live model must not be replaced without explicit approval.

---

# 11. Database and Persistence

Implement a clean persistence layer.

The existing Freqtrade database schema may be used as a migration reference, but do not tightly couple the new application to Freqtrade internals.

Use SQLAlchemy ORM and Alembic migrations.

## 11.1 Required tables

### exchanges

Stores exchange configuration and connection metadata.

### markets

Stores supported market symbols, contract information and precision.

### candles

Stores historical market data or references to Parquet datasets.

### trades

Stores the lifecycle of each position.

Required fields include:

```
id
exchange
symbol
strategy
timeframe
side
is_open
entry_price
exit_price
quantity
stake_amount
leverage
open_date
close_date
realized_profit
unrealized_profit
fees
funding_fees
stop_loss
take_profit
exit_reason
```

### orders

Stores all submitted exchange orders.

Include:

```
id
trade_id
exchange_order_id
client_order_id
symbol
side
order_type
price
average_price
amount
filled
remaining
cost
status
reduce_only
created_at
updated_at
filled_at
```

### trade_events

Stores position lifecycle events.

### order_events

Stores order status changes and exchange execution events.

### system1_decisions

Stores all model predictions.

Include:

```
id
timestamp
symbol
timeframe
action
confidence
probability_profitable
expected_return
estimated_risk
recommended_stake
recommended_leverage
model_name
model_version
feature_version
reason_codes
```

### model_registry

Stores model versions and metadata.

### pairlocks

Stores pair-level trading restrictions.

### trade_custom_data

Stores extensible trade metadata.

### system_config

Stores application settings.

### backtest_runs

Stores backtest configuration and results.

### equity_snapshots

Stores account equity and exposure history.

## 11.2 Persistence requirements

- Every submitted order must be persisted.
- Every System 1 decision must be persisted.
- Every position transition must be persisted.
- Every exchange execution event must be persisted.
- Every backtest must have a unique identifier.
- Database migrations must be version-controlled.
- Transactions must protect critical order-state changes.
- Duplicate exchange events must not produce duplicate fills.

Use decimal-safe representations for financial quantities. Avoid uncontrolled floating-point accumulation in financial accounting.

---

# 12. CLI Application

Use Typer for the command-line interface.

The CLI should be intuitive, structured and suitable for daily trading operations.

Application command:

```
s1
```

## 12.1 Command hierarchy

```
s1
|
+-- exchange
|   +-- connect
|   +-- status
|   +-- balance
|   +-- markets
|   +-- positions
|
+-- data
|   +-- download
|   +-- update
|   +-- status
|   +-- inspect
|   +-- validate
|
+-- model
|   +-- train
|   +-- evaluate
|   +-- list
|   +-- activate
|   +-- deactivate
|
+-- trade
|   +-- start
|   +-- stop
|   +-- status
|   +-- decisions
|   +-- open
|   +-- close
|   +-- list
|
+-- order
|   +-- submit
|   +-- cancel
|   +-- status
|   +-- list
|
+-- backtest
|   +-- run
|   +-- matrix
|   +-- compare
|   +-- report
|
+-- portfolio
|   +-- status
|   +-- equity
|   +-- exposure
|   +-- performance
|
+-- risk
|   +-- status
|   +-- configure
|   +-- halt
|   +-- resume
|
+-- config
|   +-- show
|   +-- validate
|
+-- api
    +-- serve
```

## 12.2 Example CLI usage

Check exchange connectivity:

```
s1 exchange status
```

Download historical data:

```
s1 data download \
    --symbol BTC/USDT:USDT \
    --timeframe 15m \
    --start 2025-01-01 \
    --end 2026-01-01
```

Inspect the model:

```
s1 model list
```

Run a backtest:

```
s1 backtest run \
    --model trader-s1 \
    --symbol BTC/USDT:USDT \
    --timeframe 15m
```

Start paper trading:

```
s1 trade start \
    --mode paper \
    --symbols BTC/USDT:USDT,ETH/USDT:USDT \
    --timeframes 15m
```

Start live trading:

```
s1 trade start \
    --mode live \
    --symbols BTC/USDT:USDT \
    --timeframes 15m \
    --confirm-live
```

Live trading must additionally require valid credentials, a configured risk profile and an explicit live-mode authorization.

View current positions:

```
s1 exchange positions
```

Close a position:

```
s1 trade close --symbol BTC/USDT:USDT
```

Emergency halt:

```
s1 risk halt
```

---

# 13. Future REST API Contract

Although the first release is CLI-only, design all application services so that they can be exposed through FastAPI.

The API must use versioned routes:

```
/api/v1/
```

The CLI and future frontend must invoke the same underlying application services.

Do not implement trading logic independently inside API route handlers.

## 13.1 System status

```
GET /api/v1/status
GET /api/v1/health
GET /api/v1/exchange/status
GET /api/v1/system/metrics
```

## 13.2 Market data and charts

```
GET /api/v1/markets
GET /api/v1/markets/{symbol}
GET /api/v1/markets/{symbol}/ticker
GET /api/v1/markets/{symbol}/orderbook
GET /api/v1/markets/{symbol}/trades
GET /api/v1/markets/{symbol}/candles
GET /api/v1/markets/{symbol}/indicators
```

Candle query parameters:

```
timeframe
start
end
limit
```

The candle endpoint must support every supported timeframe, including derived intervals.

Return chart-ready OHLCV data.

## 13.3 Trading operations

```
GET    /api/v1/trades
GET    /api/v1/trades/{trade_id}
GET    /api/v1/trades/open
GET    /api/v1/trades/{trade_id}/events
POST   /api/v1/trades/open
POST   /api/v1/trades/{trade_id}/close
POST   /api/v1/trades/{trade_id}/reduce
```

## 13.4 Order management

```
GET    /api/v1/orders
GET    /api/v1/orders/{order_id}
POST   /api/v1/orders
DELETE /api/v1/orders/{order_id}
GET    /api/v1/orders/open
GET    /api/v1/orders/history
```

## 13.5 System 1 decisions

```
GET  /api/v1/decisions
GET  /api/v1/decisions/{decision_id}
POST /api/v1/decisions/evaluate
GET  /api/v1/decisions/latest
```

## 13.6 Model management

```
GET  /api/v1/models
GET  /api/v1/models/{model_id}
POST /api/v1/models/train
POST /api/v1/models/{model_id}/activate
POST /api/v1/models/{model_id}/deactivate
GET  /api/v1/models/{model_id}/metrics
```

Training must be asynchronous for longer-running jobs.

## 13.7 Portfolio and account

```
GET /api/v1/account/balance
GET /api/v1/account/equity
GET /api/v1/account/positions
GET /api/v1/account/exposure
GET /api/v1/account/performance
GET /api/v1/account/history
```

## 13.8 Backtesting

```
POST /api/v1/backtests
GET  /api/v1/backtests
GET  /api/v1/backtests/{backtest_id}
GET  /api/v1/backtests/{backtest_id}/trades
GET  /api/v1/backtests/{backtest_id}/equity
GET  /api/v1/backtests/{backtest_id}/metrics
```

## 13.9 Risk management

```
GET  /api/v1/risk/status
GET  /api/v1/risk/config
PUT  /api/v1/risk/config
POST /api/v1/risk/halt
POST /api/v1/risk/resume
```

## 13.10 Real-time frontend communication

Prepare WebSocket endpoints:

```
/ws/v1/market/{symbol}
/ws/v1/trades
/ws/v1/orders
/ws/v1/decisions
/ws/v1/portfolio
/ws/v1/system
```

These endpoints should support a future dashboard without changing the underlying event architecture.

---

# 14. Future Charting Requirements

Prepare chart-ready data structures.

The future frontend should be able to display:

1. Candlestick charts.
2. Volume charts.
3. Moving averages.
4. Momentum indicators.
5. Volatility indicators.
6. Entry markers.
7. Exit markers.
8. Stop-loss levels.
9. Take-profit levels.
10. System 1 decisions.
11. Equity curves.
12. Drawdown charts.

The backend must provide historical and real-time data consistently.

A chart must be able to display:

- Price candles.
- Long entry markers.
- Short entry markers.
- Exit markers.
- Position duration.
- Realized profit.
- Model confidence.
- Exit reason.

Do not make the charting layer responsible for calculating trading decisions.

---

# 15. Configuration and Secrets

Use YAML configuration files with environment-variable overrides.

Example:

```
application:
  name: system1
  environment: development
  timezone: UTC

exchange:
  name: bybit
  market_type: linear
  testnet: true

  websocket:
    enabled: true
    reconnect: true

  rest:
    enabled: true
    rate_limit: true

trading:
  mode: paper
  default_leverage: 1
  default_stake: 100
  max_open_positions: 3
  default_timeframe: 15m

system1:
  model: trader_s1_15m
  confidence_threshold: 0.70
  inference_timeout_ms: 100

risk:
  max_daily_loss_pct: 2.0
  max_drawdown_pct: 10.0
  max_position_exposure_pct: 10.0
  enable_kill_switch: true

database:
  url: sqlite:///data/system1.db

market_data:
  storage: parquet
  directory: data/market
```

These values are initial configuration examples, not validated trading recommendations.

Never commit exchange API keys.

Use environment variables or a secure secrets provider.

Do not enable withdrawal permissions on exchange API keys.

---

# 16. Technology Stack

Use the following initial technology stack.

| Component              | Technology                    |
| ---------------------- | ----------------------------- |
| Language               | Python 3.12+                  |
| CLI                    | Typer                         |
| Terminal output        | Rich                          |
| Exchange REST          | CCXT                          |
| Exchange WebSocket     | pybit                         |
| Async processing       | asyncio                       |
| API                    | FastAPI                       |
| ORM                    | SQLAlchemy                    |
| Migrations             | Alembic                       |
| Database               | SQLite initially              |
| Historical data        | Parquet                       |
| Data processing        | Pandas / NumPy                |
| ML baseline            | LightGBM / scikit-learn       |
| Optional deep learning | PyTorch                       |
| Validation             | Pydantic                      |
| Testing                | pytest                        |
| Logging                | structlog or standard logging |
| Packaging              | pyproject.toml                |
| Documentation          | Markdown                      |

Avoid introducing additional frameworks unless there is a concrete technical requirement.

---

# 17. Suggested Project Structure

Use a modular structure similar to:

```
system1/
|
+-- pyproject.toml
+-- README.md
+-- config/
|   +-- default.yaml
|   +-- development.yaml
|   +-- production.yaml
|
+-- src/
|   +-- system1/
|       +-- __init__.py
|       +-- main.py
|
|       +-- cli/
|       |   +-- app.py
|       |   +-- exchange.py
|       |   +-- data.py
|       |   +-- trade.py
|       |   +-- order.py
|       |   +-- model.py
|       |   +-- backtest.py
|       |   +-- portfolio.py
|       |   +-- risk.py
|
|       +-- core/
|       |   +-- events.py
|       |   +-- types.py
|       |   +-- enums.py
|       |   +-- exceptions.py
|       |   +-- settings.py
|
|       +-- exchange/
|       |   +-- base.py
|       |   +-- bybit.py
|       |   +-- websocket.py
|       |   +-- ccxt_client.py
|       |   +-- reconciler.py
|
|       +-- market_data/
|       |   +-- downloader.py
|       |   +-- streams.py
|       |   +-- candles.py
|       |   +-- resampling.py
|       |   +-- storage.py
|       |   +-- indicators.py
|
|       +-- features/
|       |   +-- builder.py
|       |   +-- schema.py
|       |   +-- validation.py
|       |   +-- historical.py
|
|       +-- models/
|       |   +-- base.py
|       |   +-- system1.py
|       |   +-- inference.py
|       |   +-- training.py
|       |   +-- registry.py
|       |   +-- artifacts.py
|
|       +-- risk/
|       |   +-- engine.py
|       |   +-- limits.py
|       |   +-- exposure.py
|       |   +-- kill_switch.py
|
|       +-- execution/
|       |   +-- engine.py
|       |   +-- order_manager.py
|       |   +-- position_manager.py
|       |   +-- order_validator.py
|       |   +-- fills.py
|
|       +-- backtesting/
|       |   +-- engine.py
|       |   +-- broker.py
|       |   +-- simulator.py
|       |   +-- metrics.py
|       |   +-- validation.py
|
|       +-- persistence/
|       |   +-- database.py
|       |   +-- models.py
|       |   +-- repositories/
|       |   +-- migrations/
|
|       +-- analytics/
|       |   +-- performance.py
|       |   +-- reporting.py
|       |   +-- equity.py
|
|       +-- api/
|           +-- app.py
|           +-- dependencies.py
|           +-- routes/
|           +-- schemas/
|
+-- tests/
|   +-- unit/
|   +-- integration/
|   +-- exchange/
|   +-- backtesting/
|   +-- models/
|   +-- api/
|
+-- data/
|   +-- market/
|   +-- models/
|   +-- reports/
|
+-- scripts/
```

The exact structure may be adjusted to improve cohesion, but do not collapse all functionality into a single module.

---

# 18. Testing and Validation

Testing is mandatory.

## 18.1 Unit tests

Test:

- Feature generation.
- System 1 output validation.
- Risk calculations.
- Order validation.
- Timeframe conversion.
- Candle resampling.
- Profit calculations.
- Fee calculations.
- Funding calculations.
- Position state transitions.

## 18.2 Exchange integration tests

Use Bybit testnet.

Test:

- Authentication.
- Market retrieval.
- Balance retrieval.
- Position retrieval.
- Order submission.
- Order cancellation.
- Partial fills.
- Full fills.
- Position closing.
- Stop-loss placement.
- WebSocket reconnection.
- REST reconciliation.

## 18.3 Backtesting tests

Verify:

- No lookahead bias.
- Correct chronological ordering.
- Correct fee accounting.
- Correct position sizing.
- Correct short-side calculations.
- Correct stop-loss execution.
- Correct monthly candle boundaries.
- Correct 3-minute and 3-day resampling.
- Consistency between live and backtest feature generation.

## 18.4 Safety tests

Explicitly test:

- Duplicate order prevention.
- Exchange disconnection during order submission.
- Process restart with existing positions.
- Unexpected exchange positions.
- Missing market data.
- Invalid model output.
- Risk-limit violations.
- Kill-switch activation.
- Failed order cancellation.

---

# 19. Observability and Reporting

The CLI must provide meaningful operational information.

Example:

```
SYSTEM 1 TRADING PLATFORM
---------------------------------------------
Exchange:          Bybit
Connection:        Connected
Environment:       TESTNET
Trading mode:      PAPER
System 1 model:    trader-s1
Model status:      Loaded
WebSocket:         Healthy
REST:              Available

ACCOUNT
---------------------------------------------
Balance:           10,000 USDT
Equity:            10,120 USDT
Open positions:    2
Unrealized PnL:    +120 USDT

SYSTEM 1
---------------------------------------------
Latest decision:   GO_LONG
Symbol:            BTC/USDT:USDT
Confidence:        82%
Inference latency: 4 ms

RISK
---------------------------------------------
Daily loss:        0.2%
Maximum exposure:  10%
Kill switch:       DISABLED
```

Values above are illustrative.

Provide structured logs and machine-readable JSON output for automation.

Track:

- Inference latency.
- Feature-generation latency.
- WebSocket latency.
- REST response latency.
- Order acknowledgement latency.
- Fill latency.
- Reconnection events.
- Model errors.
- Reconciliation discrepancies.

---

# 20. Security and Operational Reliability

The application must:

- Keep credentials outside source control.
- Use environment-variable secrets.
- Support testnet and production separation.
- Avoid withdrawal permissions.
- Validate all order parameters.
- Implement idempotent order submission.
- Maintain an auditable decision history.
- Recover local state after process restarts.
- Reconcile positions and orders with the exchange.
- Avoid uncontrolled concurrent order submissions.
- Handle graceful shutdown.
- Preserve open-position protection.
- Provide an emergency halt mechanism.

Never assume the local database is the final authority on live exchange positions.

For live execution, exchange-confirmed state must be reconciled against locally persisted state.

---

# 21. Development Phases

Implement the project incrementally.

Do not attempt to implement the entire platform in one development pass.

## Phase 1 — Foundation and Bybit Connectivity

Deliver:

- Python package.
- Typer CLI.
- Configuration management.
- Database setup.
- SQLAlchemy models.
- Bybit adapter.
- CCXT REST connectivity.
- WebSocket connectivity.
- Market metadata.
- Account balance.
- Position retrieval.
- Connection health checks.

Acceptance criteria:

- The CLI can connect to Bybit testnet.
- The CLI can retrieve account information.
- WebSocket market streams work.
- REST fallback works.
- Database migrations run successfully.

## Phase 2 — Market Data Infrastructure

Deliver:

- Historical data downloader.
- Candle persistence.
- Multiple symbols.
- All requested timeframes.
- Timeframe resampling.
- Data validation.
- Download recovery.
- Market data inspection commands.

Acceptance criteria:

- Historical data can be downloaded.
- Duplicate candles are prevented.
- Missing data is detected.
- 3m and 3d candles are correctly derived.
- Monthly candles use calendar-month boundaries.

## Phase 3 — System 1 Engine

Deliver:

- Feature-generation pipeline.
- Model interface.
- Initial baseline model.
- Prediction output contract.
- Confidence estimation.
- Decision persistence.
- Model registry.
- Training and evaluation commands.

Acceptance criteria:

- The model can load independently.
- It can evaluate a market observation.
- It returns a valid structured decision.
- Decisions are persisted.
- Inference latency is measured.
- Invalid predictions are rejected.

If no trained model exists, the application must report that the model is unavailable. Do not silently substitute arbitrary trading rules and describe them as System 1.

## Phase 4 — Risk and Order Execution

Deliver:

- Risk engine.
- Order manager.
- Order persistence.
- Position manager.
- Market and limit orders.
- Partial-fill handling.
- Stop-loss and take-profit.
- Exit decisions.
- Exchange reconciliation.
- Kill switch.

Acceptance criteria:

- Approved decisions can create testnet orders.
- Orders are persisted.
- Position state reflects actual fills.
- System 1 can issue an exit decision.
- Exit orders use reduce-only semantics where supported.
- Restart recovery works.

## Phase 5 — Backtesting

Deliver:

- Backtesting engine.
- Historical execution simulation.
- Fee and slippage models.
- Funding-rate accounting.
- All requested timeframes.
- Performance metrics.
- Walk-forward validation.
- Report generation.

Acceptance criteria:

- Backtests use the same feature and inference interfaces as live trading.
- No lookahead bias is present.
- Results are reproducible.
- Results can be compared across timeframes.

## Phase 6 — Paper Trading

Deliver:

- Continuous trading loop.
- Real-time market updates.
- System 1 inference.
- Simulated order execution.
- Persistent positions.
- Risk management.
- Performance monitoring.

Acceptance criteria:

- The system operates continuously.
- Decisions are generated from live market data.
- Paper positions are persisted.
- Exits are triggered by System 1 decisions.
- Restart recovery is successful.

## Phase 7 — Live Trading

Deliver:

- Explicit live-mode authorization.
- Production credentials.
- Exchange-side protection.
- Live reconciliation.
- Risk limits.
- Emergency halt.
- Operational reporting.

Acceptance criteria:

- Testnet integration tests pass.
- Paper trading has been validated.
- Order duplication tests pass.
- Recovery tests pass.
- Risk controls are operational.
- Live mode cannot be activated accidentally.

## Phase 8 — Future API and Frontend Integration

Deliver:

- FastAPI application.
- Versioned endpoints.
- API authentication.
- Chart data endpoints.
- Trading endpoints.
- Order-management endpoints.
- Portfolio endpoints.
- WebSocket event broadcasting.
- API documentation.

The CLI must continue to work independently of the API.

---

# 22. Agent Development Instructions

The development agent must follow these instructions.

1. Inspect the repository before modifying or creating files.
2. Identify existing reusable components and dependencies.
3. Do not overwrite existing working functionality without justification.
4. Implement one development phase at a time.
5. Maintain consistent naming conventions.
6. Use type hints and Pydantic validation.
7. Use dependency injection for exchange, database and model services.
8. Keep exchange-specific logic out of the System 1 engine.
9. Keep business logic out of CLI command handlers.
10. Implement automated tests alongside functionality.
11. Use mocks for unit tests and Bybit testnet for exchange integration tests.
12. Never use live credentials in automated tests.
13. Document every CLI command.
14. Document every API contract.
15. Maintain database migrations.
16. Avoid unnecessary abstractions and premature optimisation.
17. Do not introduce placeholder implementations that appear operational.
18. Do not claim that a model is predictive until it has been trained and evaluated.
19. Do not claim an exchange order succeeded until exchange confirmation is received.
20. Report completed functionality, test results and outstanding limitations at the end of each phase.

At the end of each phase, provide:

- Files created or modified.
- Architectural decisions.
- Implemented functionality.
- Test results.
- Known limitations.
- Remaining tasks.

Do not proceed to live trading merely because the previous development phase has been completed.

---

# 23. Definition of Done

The first production-capable CLI release must demonstrate the following complete workflow:

```
1. Connect to Bybit.
          |
2. Download historical market data.
          |
3. Build market features.
          |
4. Load a trained System 1 model.
          |
5. Run historical backtests.
          |
6. Start paper trading.
          |
7. Receive live market data.
          |
8. Generate System 1 decisions.
          |
9. Validate decisions against risk controls.
          |
10. Submit orders.
          |
11. Persist orders and positions.
          |
12. Monitor open positions.
          |
13. Generate exit decisions.
          |
14. Submit closing orders.
          |
15. Reconcile exchange state.
          |
16. Generate performance reports.
```

The application must be able to run this workflow without requiring a web frontend.

# 24. Final Architectural Objective

Build a reliable, modular trading platform in which System 1 is the central intelligence responsible for fast predictive decisions.

The exchange adapter provides market access and execution.

The risk engine controls what the system is permitted to do.

The persistence layer maintains the complete trading history.

The backtesting engine evaluates the decision policy against historical market conditions.

The CLI provides operational control.

The future REST API exposes the same capabilities to a frontend.

The long-term objective is to create an exchange-independent System 1 trading platform capable of running multiple predictive models, strategies, symbols and timeframes through a common execution and risk-management infrastructure.

**The primary engineering priority is correctness, reproducibility and reliable execution before trading sophistication.**

## **Implementation notes**

I would give the development agent three additional architectural constraints that are particularly important for this project:

1. **Use one decision interface for live trading and backtesting.** Otherwise, you risk developing a model that performs well in backtesting but behaves differently in production.
2. **Use WebSocket for real-time events and CCXT REST for recovery and exchange operations.** Do not treat REST polling as an equivalent replacement for a functioning streaming connection.
3. **Keep the model independent of Freqtrade's database schema.** Import historical records through an adapter if needed, but build the new platform around its own domain model.

My suggested initial implementation target is Phase 1 through Phase 3, with the remaining phases implemented incrementally. This gives you a working exchange connection, historical data infrastructure and the central System 1 decision engine before introducing autonomous order execution.
