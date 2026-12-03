# System 1 Trader (`trader-s1`) — Inference Quickstart

`trader-s1` (`v1.0.0`) is a CPU-native **System 1 Trading Decision Model** (`docs/TRADER_ENG_SPEC.md` §4.1–§4.4) distilled from **TypeSafe `Jev` (`jev-1.14.0`)** and calibrated across `872` Binance & Bybit futures trades.

- **Recommended Artifact**: `models/trader_s1_15m` (`+9.08%` unseen holdout return, `80%` WR, `PF 4.27`, Entry ECE `0.053`, Position ECE `0.066` vs `-69.0%` raw baseline).
- **First-Principles Excursion & Kelly Laws (`trader_s1/physics.py`, `rosolver_study/`)**: Dimensionally verified (`rosolver` `v0.2.0`), peer-review scale-audited, and Huber-calibrated across `850` Binance + Bybit trades (`S_mae = 0.7921 A_atr sqrt(sigma_hr tau_hr) + 12.9841 F_fee`, `G_mfe = 2.0084 A_atr sqrt(sigma_hr tau_hr) + 14.5592 F_fee`, saturating envelope `0.0757 W_stake (1 - exp(-1.0231 sigma_hr tau_hr))`, and volatility/drawdown-damped fractional Kelly verified via `DOP853` & `Radau` stiff ODEs).
- **Recommended Polling Pattern**: Poll your exchange/WebSocket loop every **`1m` (or tick)** for fast execution/stop monitoring, but pass **strictly closed `15m` candles** (`filter_closed_bars` or `resample_ohlcv`) into `trader-s1` so indicator windows match multi-hour holding horizons without forming-bar flicker.

## Platform CLI & Make Targets

The trading platform lives in `src/system1/` and runs unbuffered via the `s1` alias or `Makefile`:

```bash
# Enable `s1` alias (`PYTHONPATH=src .venv/bin/python -u -m system1`)
source scripts/env.sh

# Common Make targets (SYMBOLS/TIMEFRAMES default to config/default.yaml trading.*; override inline)
make trade-start                                            # start paper loop over trading.symbols (26 USDC perps), 15m
make trade-start SYMBOLS="BTC/USDC:USDC,ETH/USDC:USDC" STAKE=200 REPORT_INTERVAL=15
make trade-status                                           # loop heartbeat & counters
make trade-list                                             # all trades (`make trade-open` for open only)
make trade-decisions SYMBOL="BTC/USDC:USDC" LIMIT=20        # recent System 1 decisions
make trade-stop                                             # stop trading loop
make status                                                 # operational dashboard
make config-show                                            # resolved config (secrets redacted)
make config-validate                                        # validate config
make pnl                                                    # snapshot unrealized PnL (`make pnl-watch` to auto-refresh)
make archive-db                                             # WAL-safe snapshot of data/system1.db -> data/archives/
make clean-db                                               # stop trader, wipe & rebuild data/system1.db, activate trader_s1_15m, verify empty
make calibrate                                              # rebuild & calibrate trader_s1_15m
make infer                                                  # offline inference smoke check
make test                                                   # run full pytest suite
```

Configuration precedence is `environment > profile YAML > default.yaml > code defaults`; `trading.mode` defaults to `paper`. Physics/SL/TP/Kelly overrides live in `config/physics.yaml`. See `docs/SPRINTS.md`, `docs/CLI.md`, `docs/PRODUCTION_DEPLOYMENT_CHECKLIST.md`, and `docs/notes/rosolver_first_principles_report.pdf`.

### `make clean-db` semantics

`make clean-db` is a *checked* operation implemented in `scripts/clean_db.py`:

1. Signals the active trader (persisted PID from `system_config['trading.loop']`) and waits for it to exit (SIGTERM, then SIGKILL escalation).
2. **Refuses to delete anything** if the trader cannot be stopped, so the database is never unlinked underneath a live writer.
3. Deletes the SQLite database plus its `-wal` / `-shm` sidecars.
4. Rebuilds the schema, registers the configured artifact, and activates it.
5. Verifies that `trades`, `orders`, `system1_decisions`, `backtest_runs`, and `equity_snapshots` are all empty; a non-zero exit code means the clean failed.

It does **not** restart the trader. Start it again explicitly with `make trade-start`.
Run `make archive-db` first if the old history is worth keeping.

## 1. CLI Inference

```bash
# Default: loads models/trader_s1_15m and evaluates strictly closed 15m bars
python3 scripts/infer_demo.py --symbol "BTC/USDT:USDT"

# Offline / air-gapped smoke check
python3 scripts/infer_demo.py --offline
```

## 2. Python API (`1m` Loop -> Closed `15m` Inference)

```python
from trader_s1 import SystemOneTraderModel, filter_closed_bars, resample_ohlcv

model = SystemOneTraderModel.load("models/trader_s1_15m")

# Option A: If fetching 15m exchange klines directly, strip any forming candle:
bars_15m = filter_closed_bars(raw_15m_klines, timeframe_mins=15)

# Option B: If streaming 1m klines on a 1m loop, roll closed 1m bars into closed 15m bars:
# bars_15m = resample_ohlcv(raw_1m_klines, target_mins=15)

# 1. Entry evaluation (flat)
entry = model.evaluate_entry(
    symbol="BTC/USDT:USDT",
    timeframe="15m",
    ohlcv=bars_15m,
    base_stake=100.0,
    default_leverage=1.0,
)

# 2. Position management (can run every 1m using live price PnL + latest closed 15m structure!)
pos = model.evaluate_position(
    trade_id="trade-001",
    symbol="BTC/USDT:USDT",
    ohlcv=bars_15m,
    position_state={
        "is_short": 0.0,
        "unrealized_pnl_pct": live_upnl_pct,   # updated live every 1m / tick
        "mfe_pct": live_mfe_pct,
        "mae_pct": live_mae_pct,
        "mfe_giveback_pct": max(0.0, live_mfe_pct - max(live_upnl_pct, 0.0)),
        "elapsed_minutes": elapsed_mins,
        "elapsed_bars": elapsed_mins / 15.0,
        "dist_to_stop_pct": dist_to_stop_pct,
        "leverage": 1.0,
    },
)
```

## 3. Re-Calibrate & Test

```bash
python3 scripts/build_and_calibrate_s1.py --timeframe 15
pytest -q tests/test_trader_s1.py
```
