# Full Application Audit — System 1 Trader (`system-one-trader`)

**Date:** 2026-12-02  
**Scope:** Line-by-line audit of all `60+` modules across `src/system1/` (`core`, `exchange`, `execution`, `risk`, `trading`, `cli`, `services`, `persistence`, `models`, `features`, `market_data`, `backtesting`), `trader_s1/`, `config/`, and `Makefile`.

---

## Executive Diagnosis: Why the Platform Feels Buggy

Although `28/28` unit tests pass, the codebase currently consists of **two disconnected halves**:
1. A working core ML package (`trader_s1/`) and basic SQLite paper loop (`src/system1/trading/loop.py`).
2. Roughly **40+ scaffolded `src/system1/` modules** (`execution/`, `backtesting/`, `risk/kill_switch.py`, `services/`, and `11` CLI subcommands) that are either **unwired dead code**, **ephemeral in-memory stubs** that lose state when a CLI command exits, or contain **immediate runtime crashes** (`ImportError`, `NameError`, `AttributeError`, `TypeError`) never exercised by unit tests.

### Immediate Explanation of Your Latest `60k+` BTC Run (`00:44:58` – `00:47:11 UTC`)
1. **Why BTC still showed `60,884` (`60k+`) instead of Mainnet (`~59,560`)**:
   - Running `s1 trade start` via shell alias (instead of `make trade-start`) bypassed `Makefile`'s `SYSTEM1_EXCHANGE__TESTNET=false` override and loaded `config/default.yaml` + `config/development.yaml` (`exchange.testnet: true`).
   - Additionally, `ExchangeService.connect(testnet: bool = True)` (`src/system1/services/exchange_service.py:16`) defaults `testnet=True` whenever a caller omits the flag, and `s1` alias did not set `SYSTEM1_EXCHANGE__TESTNET=false`.
2. **Rapid Same-Candle Churn (`opened: 11, closed: 11` in 2 minutes)**:
   - `PaperTradingLoop` (`src/system1/trading/loop.py`) has **no per-bar entry deduplication/cooldown** and **no minimum hold window** before `PositionHead` (`model_exit`) runs.
   - On Tick 1, `BTC/USDT:USDT` opened `SHORT` @ `60884.52`; `5s` later (`elapsed_minutes = 0.08`, out-of-distribution for a position head trained on multi-hour swings), `evaluate_position` returned `EXIT`, closing the trade; `5s` later on the **exact same 15m candle**, `_evaluate_entry` immediately re-opened the identical `SHORT`, repeating **11 times in 130 seconds**.

---

## P0 — Critical Defects (Runtime Crashes, Safety Bypass & Data Corruption)

| ID | Location | Defect & Root Cause | Impact |
| :--- | :--- | :--- | :--- |
| **P0-01** | `src/system1/trading/loop.py:185-505` | **Same-bar churn & ignored `PositionDecision` controls**: No per-candle entry lock (`last_traded_candle_ts`), no `min_hold_minutes` grace before `model_exit`, and `_manage_position` ignores `REDUCE_POSITION`, `INCREASE_POSITION`, and trailing `recommended_stop_loss` / `recommended_take_profit` updates. | Infinite open/close fee bleed every 10s on one 15m bar; dynamic trailing stops never update in DB. |
| **P0-02** | `src/system1/trading/loop.py:217, 260-285` | **Live context shift & bypassed risk circuit breakers**: Hardcodes `max_drawdown=0.0`, `consecutive_losses=0`, `pair_exposure=0.0`, passes lifetime `realised` as `daily_pnl`, and never calls `context_from_history()` (`prior_avg_slippage_bps=2.0` sits `+4.37σ` from training mean `0.133`). | Drawdown, loss-streak, and pair-exposure limits never fire; model sees distorted context features. |
| **P0-03** | `src/system1/cli/risk.py:45-62`, `src/system1/services/risk_service.py:18-51` | **Non-persistent in-memory Kill Switch & Risk Config**: `s1 risk halt`, `resume`, and `configure` mutate process-local RAM and exit; `halt()` doesn't even call `self.engine.activate_kill_switch()`. `cli/risk.py:40` also leaks `service` from `locals()` into `configure(**kwargs)`. | **Safety hazard**: `s1 risk halt` prints `"active": true` while the running trading loop continues opening trades unaffected. |
| **P0-04** | `src/system1/cli/trade.py:180-185`, `src/system1/services/trading_service.py:38-120` | **Broken `s1 trade stop`, stale `s1 trade status`, and crashing `--mode live`**: `s1 trade stop` sets `_loop = None` in a new process without signaling the running PID in `system_config["trading.loop"]`. `s1 trade status` reports dead crashed PIDs as `"running"`. `--mode live` passes auth checks then crashes in `PaperTradingLoop.__init__` (`ValueError: only accepts mode='paper'`). | Cannot stop background trader via CLI; live mode cannot start; status lies after crashes. |
| **P0-05** | `src/system1/cli/app.py:105-130, 165-174` | **Corrupted `s1 status` dashboard**: Reports total historical rows (`SELECT COUNT(*) FROM trades`, open + closed) as `Open pos:`, hardcodes `Balance: $10000.00` / `Equity: $10000.00` / `Unrl PnL: $0.00`, and prints static config limits (`2.0%`, `10.0%`) as current daily loss and drawdown. | Dashboard numbers do not reflect actual trades, equity, or PnL. |
| **P0-06** | `src/system1/cli/order.py:14-70`, `src/system1/services/execution_service.py:16-60` | **Fake `$50,000` ephemeral `s1 order` stack**: Hardcodes `mark_price = Decimal("50000")` for all symbols (ETH/SOL fill at `$50k`), never writes to SQLite, `cancel` always returns `false`, and `list` ignores `--symbol`/`--status` and returns `open_orders: 0`. | Entire `s1 order` CLI group is non-functional. |
| **P0-07** | `src/system1/services/data_service.py:24-33` | **`s1 data download` immediate `ImportError` + `AttributeError`**: Imports non-existent `CCXTClient` from `market_data.downloader`, then passes `CCXTClient` (`fetch_ohlcv`) where `HistoricalDownloader` expects `get_ohlcv`. | Market data downloading crashes immediately on start. |
| **P0-08** | `src/system1/persistence/repositories/candle_repository.py:45-67`, `src/system1/market_data/storage.py:160-163` | **Inverted `LIMIT` returns oldest candles**: Both SQLite `CandleRepository.range` and `ParquetCandleStore.read` sort `ASC` before `LIMIT N`. | Querying latest `N` bars without `start` returns the **oldest `N` bars in history**. |
| **P0-09** | `src/system1/features/builder.py:30-37` | **Mid-candle lookahead bug**: `_point_in_time()` checks `row[0] <= decision_ts` (`open_ts <= decision_ts`) instead of `row[0] + tf_ms <= decision_ts`. | Leaks future high/low/close of currently forming bar into features. |
| **P0-10** | `src/system1/backtesting/engine.py:84, 92, 139, 153, 168, 289` | **6 separate crashes/corruptions in `BacktestEngine`** + stubbed `BacktestService`: Missing `config.risk` & `config.exchange` (`AttributeError`), undefined `candle` (`NameError`), `Decimal + float` (`TypeError`), fractional SL/TP `0.015` treated as `$0.015` price, `StatisticsError` on 1 losing trade, and `BacktestService.run()` (`backtest_service.py:17-35`) is a `pass` stub returning `0` trades. | Backtesting CLI and engine are completely non-functional. |
| **P0-11** | `src/system1/models/training.py:198-245` | **`train_market_model` omits Position Head & inverts Short Win Rate**: Never calls `model.fit_position(...)` (`AssertionError` crash on first open trade), and scores profitable shorts (`realized_ret < -fee`) as losses. | Any model trained via `s1 model train` / `training.py` crashes on position management. |

---

## P1 — High-Severity Architecture, Exchange & Execution Defects

1. **Unwired `src/system1/execution/` Stack (`X-01` – `X-06`)**:
   - `ExecutionEngine`, `OrderManager`, `OrderValidator`, `PositionManager`, and `ExitManager` have **zero callers** in runtime flows, and contain severe internal bugs (`ExecutionEngine` passes `price` as `leverage` -> `70,000x`, `OrderManager.apply_exchange_state` has an unreachable `elif info.status == "FILLED":` branch, `BybitAdapter` float `precision` crashes `Decimal("0.1") ** float`, and `verify_exchange_stops` checks `liquidation_price` instead of stop orders).
2. **Exchange & WebSocket Defects (`EX-01` – `EX-06`)**:
   - `CCXTClient._call` retries non-idempotent `create_order` up to 3 times on timeout (duplicate live order risk).
   - `BybitWebSocketClient` calls `asyncio.Queue` from a background OS thread (`pybit` thread-safety violation), passes invalid `"15m"` interval to Bybit v5 (`"15"` required), and `s1 stream run` publishes to an `EventBus` with zero subscribers (`EventBus.subscribe` defaults to `lane="system"`, missing `"market"` and `"execution"` events).
   - `cli/exchange.py` never disconnects `ExchangeService`, leaking unclosed `aiohttp` sessions on every command.
3. **11 Stubbed CLI Subcommands**:
   - `s1 trade open`, `s1 trade close`, `s1 portfolio status|equity|exposure|performance`, `s1 backtest run|matrix|compare|report`, `s1 data update`, `s1 model evaluate`, `s1 model train`, `s1 stream status`, `s1 db upgrade`.
4. **Model Registry Collision (`src/system1/models/registry.py:21-33`)**:
   - All 3 shipped artifacts (`trader_s1_15m`, `trader_s1_1m`, `trader_s1_v1`) share `("trader-s1", "1.0.0")` in `manifest.json`, overwriting each other on `sync()`, while `read_manifest` reads `"metrics"` instead of `"metadata"`.
5. **Config & Temporary Loose Overrides**:
   - `config/default.yaml` (`min_confidence: 0.25`) and `config/physics.yaml` (`conf_threshold_override: 0.25`) currently hold temporary 15-minute test overrides, and `scripts/env.sh` / `~/.zshrc` `s1` alias did not set `SYSTEM1_EXCHANGE__TESTNET=false`.

---

## Recommended Phased Remediation Plan

1. **Phase 1 — Rock-Solid Paper/Live Trading Loop & Mainnet Price Feed (Immediate)**:
   - Set `SYSTEM1_EXCHANGE__TESTNET=false` in `scripts/env.sh` + `~/.zshrc` `s1` alias (or add `--mainnet/--testnet` CLI flag defaulting paper mode to mainnet public feed) so `s1` and `make trade-start` always match Bybit UI prices.
   - Add **per-candle entry deduplication** (`(symbol, timeframe, last_closed_candle_ts)` lock so a pair trades at most once per closed `15m` bar) + **`min_hold_minutes` grace window** (e.g. `15m`) before `model_exit` + **live trailing SL/TP updates** + `REDUCE_POSITION` support in `PaperTradingLoop`.
   - Wire real rolling historical context (`context_from_history` fixed for SQLite datetimes + training-aligned defaults) and real `daily_pnl`, `max_drawdown`, `consecutive_losses`, and leveraged `exposure` into `PaperTradingLoop` & `RiskEngine`.
   - Restore production GRG-calibrated thresholds (`0.40 / 0.35 / 0.001`) once your loose execution test is done.
2. **Phase 2 — Fix Persisted CLI Control Plane (`status`, `trade stop`, `risk halt`, `order`, `portfolio`)**:
   - Fix `s1 status` and `s1 portfolio` to compute real open position count, realized + unrealized PnL, balance, equity, and drawdown from SQLite + live marks.
   - Persist `KillSwitch` and `RiskLimits` in `system_config` so `s1 risk halt/resume/configure` immediately take effect inside any running `PaperTradingLoop`, and make `s1 trade stop` send `SIGTERM` to the active loop PID (with dead-PID detection in `s1 trade status`).
   - Wire `s1 order` and `s1 trade open/close` to real SQLite `OrderRepository`/`TradeRepository` + live exchange ticker prices (removing hardcoded `$50,000`).
3. **Phase 3 — Fix Market Data, Backtesting, Model Registry & Exchange Hardening**:
   - Fix `DataService.download`, `CandleRepository.range` / `ParquetCandleStore.read` (`DESC` + reverse for latest `limit`), `_point_in_time` lookahead (`row[0] + tf_ms <= decision_ts`), all 6 `BacktestEngine` bugs + `BacktestService`, `CCXTClient` idempotent retry rules, and `BybitWebSocketClient` thread-safe `call_soon_threadsafe` + Bybit v5 interval mapping.

---

## Post-Audit Remediation — Confidence-Threshold Configuration Split

**Status:** Fixed. 48 tests pass.

### Symptom

Lowering the configured confidence threshold produced no entries and the loop logged
`entry_risk_rejected` while every model action was `DO_NOTHING`.

### Root causes

1. **Dead configuration key.** `config/default.yaml` → `system1.confidence_threshold` was
   never read by any runtime code path. The live `PaperTradingLoop` built
   `InferenceEngine(model)` with the default `confidence_threshold=0.0`, so the key had
   no effect on live trading at all.
2. **Live/backtest disagreement.** The backtest engine passed `config.risk.min_confidence`
   to `InferenceEngine`, while the live loop passed nothing. The same threshold name meant
   two different things depending on which engine ran.
3. **Two independent gates with confusing names.** The *model* gate
   (`config/physics.yaml` → `entry.conf_threshold_override`) decides `GO_LONG`/`GO_SHORT`
   vs `DO_NOTHING`. The *risk* gate (`risk.min_confidence`) evaluates an
   already-produced signal and emits `CONFIDENCE_BELOW_THRESHOLD`. Lowering only the
   model gate could never clear the risk gate.
4. **YAML silently overridden by the database.** `load_limits()` (`src/system1/risk/state.py`)
   replaced the *entire* `RiskLimits` object with the persisted
   `system_config['risk.limits']` row whenever it existed, so editing
   `config/default.yaml` after the first `s1 risk configure` had no effect.
5. **Physics overrides never reloaded.** `SystemOneTraderModel._get_physics_config()`
   cached the parsed `config/physics.yaml` at load time and never re-read the file, so
   runtime edits to the model gate were invisible until process restart.

### Fix

| Area | Change |
| :--- | :--- |
| `src/system1/core/settings.py` | `system1.confidence_threshold` documented as the **model-level confidence gate**; default changed `0.48 → 0.0`. |
| `src/system1/trading/loop.py` | `PaperTradingLoop` accepts `confidence_threshold` and passes it to `InferenceEngine` — the key is no longer dead. |
| `src/system1/services/trading_service.py` | Feeds `settings.system1.confidence_threshold` into the live loop. |
| `src/system1/backtesting/engine.py` | `BacktestConfig.confidence_threshold` added; engine no longer substitutes `risk.min_confidence`. Live and backtest now share one gate. |
| `src/system1/services/backtest_service.py` | Passes and persists `confidence_threshold` for run reproducibility. |
| `src/system1/risk/state.py` | `load_limits()` now merges only the fields recorded in `system_config['risk.limits.overrides']`; `save_limits()` writes that ledger; `limits_override_fields()` exposes it. |
| `src/system1/services/risk_service.py` | `configure()` pins only the fields the operator set; new `reset_overrides()` releases them; `status()` gained a `limits_source` block showing effective vs YAML values. |
| `src/system1/cli/risk.py` | New `s1 risk reset-overrides` command. |
| `trader_s1/model.py` | `_get_physics_config()` re-reads `config/physics.yaml` when the file's mtime changes, so runtime edits take effect without a restart. |

### Resulting precedence

**Model gate** (`DO_NOTHING` vs a directional signal):
`config/physics.yaml` `entry.conf_threshold_override` / `min_prob_profitable_override` /
`min_expected_return_override`, reloaded live.

**Risk gate** (`entry_risk_rejected`): `risk.min_confidence` and the other risk limits.
Effective value = DB override if the operator pinned that field, otherwise
`config/default.yaml`.

```bash
s1 risk configure --set-min-confidence 0.0   # pin -> DB wins over YAML
s1 risk reset-overrides --field min_confidence   # release -> YAML wins again
s1 risk status                               # shows effective limits + limits_source
```

## Post-Audit Remediation — Position-Head Serving Parity, Bar-Driven Inference, and `clean-db`

### Symptom

Seven recorded trades: six losses, one small win, net −0.7851 USDT on 313.62
stake. Every trade was short, every trade closed at ~15.07 minutes with
`exit_reason = model_exit`, and **every trade received an `EXIT` on its first
position evaluation, 6–12 seconds after entry**, at confidence 0.86–0.94. The
running process also logged 19 errors of the form
`ModelError: inference exceeded configured timeout of 100 ms`.

### Root causes

| # | Root cause | Evidence |
| :--- | :--- | :--- |
| 1 | **Position-context divergence.** `_manage_position` passed `context={"timeframe_mins": ...}` only, so `context_from_history` was never consulted and `prior_avg_slippage_bps` fell back to the 2.0 bps cold-start default — **+4.2σ** versus the calibrated training value (0.133). | `src/system1/trading/loop.py` (pre-fix `_manage_position`) |
| 2 | **Poll-driven position inference on out-of-distribution states.** The Position Head was evaluated every 5 seconds, seconds after entry. Its training checkpoints sit at 35% and 70% of completed trades, with `elapsed_minutes` min **15.1**, median **652.5** (≈11 h). | Position corpus: 1430 rows, elapsed min 15.1 / median 652.5; 0 rows under 15 min |
| 3 | **Live position horizon inconsistent with training.** The 15-minute minimum-hold window acted as a *forced* time exit rather than a grace period, while the entry head was trained against multi-hour outcomes. | All 7 trades closed at 15.07–15.12 min |
| 4 | **Hardcoded 100 ms inference budget.** `TradingConfig` had no timeout field, so `InferenceEngine` always used its 100 ms default regardless of configuration. | `config/default.yaml` `system1.inference_timeout_ms` was unused by the live path |
| 5 | **Sweep policy mismatch.** `scripts/experiment_tf_threshold_sweep.py` skipped any window whose class-2 (`DO_NOTHING`) probability was the argmax, whereas the live loop evaluates the *dominant directional side* and lets the thresholds veto. It also assumed a 12 bps round-trip cost versus the real 15 bps. | Pre-fix `_eval_policy_on_split` |
| 6 | **`make clean-db` was unchecked.** It ran `rm -f` on the SQLite files while the trader still held them open and never verified the result. On POSIX this unlinks the inode without terminating the writer, so the running trader keeps appending to the unlinked database while a fresh file appears at the original path. | Pre-fix `Makefile` `clean-db` target |

### Fix

| Area | Change |
| :--- | :--- |
| `src/system1/trading/loop.py` | `_manage_position` now builds context with the same `context_from_history(history, decision_ts=..., active_pairlocks=...)` call as the entry path, plus `timeframe_mins`; `position_state` additionally carries `entry_slippage_bps` and `partial_fill_ratio`. |
| `src/system1/trading/loop.py` | Position inference is **bar-driven**: it runs once per newly closed candle, after the minimum-hold grace window, and never twice for the same bar (`_last_position_candle`). Hard SL/TP checks moved *before* inference and still run on every poll using the latest forming-bar mark. The minimum-hold window is a grace period, not a forced time exit — the multi-hour training horizon is preserved. |
| `src/system1/trading/loop.py` | New `_last_closed_candle` map prevents a fresh entry on the same closed bar that closed a position (no intra-bar trade churn). |
| `src/system1/trading/loop.py` | `TradingConfig.inference_timeout_ms` added (default 1000 ms) and passed to `InferenceEngine`. |
| `src/system1/services/trading_service.py` | Feeds `settings.system1.inference_timeout_ms` into `TradingConfig`. |
| `src/system1/core/settings.py`, `config/default.yaml` | `system1.inference_timeout_ms` default `100 → 1000` ms (matches the backtest budget). |
| `scripts/experiment_tf_threshold_sweep.py` | Entry policy now mirrors live semantics (dominant directional side); round-trip cost set to the actual **0.0015** (5.5 bps taker ×2 + 2 bps slippage ×2); the Position Head is fitted and evaluated chronologically alongside the entry head; explicit acceptance criteria gate any promotion. |
| `scripts/build_and_calibrate_s1.py` | Holdout evaluation aligned to the dominant-direction policy and the 0.0015 cost. |
| `trader_s1/physics.py`, `config/physics.yaml` | `round_trip_fee_pct` `0.0012 → 0.0015` so the model's `exp_ret` estimate matches real execution cost. |
| `scripts/clean_db.py` (new), `Makefile` | `clean-db` is now a checked operation (see below). |
| `tests/cli/test_orders.py` | The order CLI tests wrote into the operator's real `data/system1.db` on every test run, so `make clean-db` was followed by rows reappearing. The fixture now points the CLI at a `tmp_path` database via `SYSTEM1_DATABASE__URL`. |

### `make clean-db` — checked clean

1. Signals the active trader (persisted PID from `system_config['trading.loop']`) and waits for exit (SIGTERM → SIGKILL escalation, zombie-aware liveness check).
2. **Refuses to delete** (exit code 3) if the trader cannot be stopped, so the database is never unlinked under a live writer.
3. Deletes the database plus its `-wal` / `-shm` sidecars.
4. Rebuilds the schema, registers the configured artifact, and activates it.
5. Verifies `trades`, `orders`, `system1_decisions`, `backtest_runs`, and `equity_snapshots` are all empty (exit code 4 on failure).

It does **not** restart the trader.

### Calibration result (live-parity sweep)

`data/experiments/grg_dual_objective_sweep.json` — **no candidate passed the
acceptance criteria, so the production artifact was not replaced.**

| Timeframe | Validation-selected thresholds | Unseen holdout | Position head (out-of-sample) |
| :--- | :--- | :--- | :--- |
| 1m | conf 0.35, p 0.30, exp 0.0005 | 0 trades | acc 0.645, ECE 0.276, EXIT rate 0.706 |
| 3m | conf 0.35, p 0.30, exp 0.0005 | 5 trades, 40% WR, −0.47%, PF 0.76 | acc 0.722, ECE 0.314, EXIT rate 0.722 |
| 5m | conf 0.35, p 0.30, exp 0.0005 | 0 trades | acc 0.752, ECE 0.275, EXIT rate 0.744 |
| **15m** | **conf 0.45**, p 0.30, exp 0.0005 | 15 trades, 73.3% WR, +12.55%, PF 2.04 | acc 0.721, ECE 0.050, EXIT rate 0.781 |

The 15m candidate failed only the minimum-sample criterion (15 holdout trades
versus the required 20), so it was rejected rather than promoted. Production
thresholds remain `0.40 / 0.35 / 0.001` with artifact `models/trader_s1_15m`.

The out-of-sample **EXIT rate of 0.78** on 15m confirms the position-head
failure mode is a property of the head itself, not of the serving path: it
calls `EXIT` on roughly four out of five checkpoints.

### Scientific limitation

The cached corpus stores realized trade outcomes and two intra-trade
checkpoints per trade. It supports **independent entry-threshold evaluation**
and **position-checkpoint classification**, but it does **not** support a
continuous multi-hour portfolio backtest: there is no bar-by-bar position
ledger to replay. No number in this section is a simulated portfolio equity
curve.

### Remaining known limitation

The Position Head's class balance (15m: HOLD 351 / EXIT 954 / REDUCE 21 /
INCREASE 104) and its 78% out-of-sample EXIT rate mean the head remains
biased toward exiting. The serving-path fixes prevent it from acting on
seconds-old, out-of-distribution positions, but the head itself still needs
relabelling — ideally against a multi-hour holding horizon — before it can be
trusted as a discretionary manager.

