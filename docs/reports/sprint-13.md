# Sprint 13 — Live trading enablement + operational hardening

**Date:** 2026-12-01
**Spec phase:** §21 Phase 7
**Status:** Complete

## Files created or modified

| Path | Purpose |
| --- | --- |
| `src/system1/services/trading_service.py` | Live mode authorization with `--confirm-live` flag and confirmation phrase `ENABLE LIVE TRADING`; credential and risk profile validation |
| `src/system1/cli/trade.py` | `s1 trade start` with `--confirm-live` and `--confirm-phrase` options |
| `src/system1/cli/app.py` | Root `s1 status` command — operational dashboard (SYSTEM 1 / ACCOUNT / RISK / EXCHANGE) |
| `src/system1/services/exchange_service.py` | `reconcile()` method for exchange vs local reconciliation (Spec §6.3, §20); `verify_exchange_stops()` for stop-loss verification (Spec §7.3); auto-connection via `_ensure_connected()` |
| `src/system1/exchange/reconciler.py` | `Reconciler` class: compares local open orders/trades with exchange state; detects missing orders, unexpected positions, missing positions |
| `src/system1/cli/exchange.py` | `s1 exchange reconcile` command with auto-connect; fixed async command handling for Typer 0.29.3 |
| `src/system1/cli/*.py` (exchange, data, model, trade) | Fixed async command handling: synchronous wrappers with `asyncio.run()` for Typer 0.29.3 compatibility |

## Architectural decisions

1. **Live mode authorization is multi-layered:** Requires (a) `trading.mode=live` in config/env, (b) `--confirm-live` CLI flag, (c) exact confirmation phrase `ENABLE LIVE TRADING`, (d) valid API credentials, (e) active System 1 model, (f) exchange adapter, (g) risk management enabled (kill switch). All must pass or command refuses with actionable error.

2. **Confirmation phrase not boolean:** Using an exact phrase `ENABLE LIVE TRADING` prevents accidental activation via `--confirm-live=true` in scripts. The phrase must be typed explicitly.

3. **Exchange service auto-connect:** Each CLI command that needs the exchange now calls `_ensure_connected()` which uses config settings to connect automatically, avoiding the need for manual `s1 exchange connect` before every command.

4. **Async command handling for Typer 0.29.3:** Typer's native async support has issues; all CLI commands now use synchronous wrappers with internal `asyncio.run()` calls.

5. **Operational dashboard sections:** The `s1 status` command renders four sections matching the spec intent:
   - **SYSTEM 1** — Model status, trading mode, live authorization, timeframe, max positions
   - **ACCOUNT** — Balance, equity, exposure, unrealized/realized PnL, open positions
   - **RISK** — Kill switch status, daily loss limit, max drawdown limit
   - **EXCHANGE** — Name, testnet/mainnet, market type, connection status

6. **Reconciliation logic:** Compares local open orders (by `client_order_id`) and open trades (by symbol) with exchange state. Reports discrepancies: missing orders on exchange, unexpected exchange positions, missing exchange positions.

## Implemented functionality

```bash
# Live mode authorization (all must pass)
s1 trade start --mode live                              # Rejected: needs --confirm-live
s1 trade start --mode live --confirm-live               # Rejected: needs phrase
s1 trade start --mode live --confirm-live --confirm-phrase "WRONG"  # Rejected: wrong phrase
s1 trade start --mode live --confirm-live --confirm-phrase "ENABLE LIVE TRADING"  # Rejected: no model/credentials

# Paper mode (requires active model)
s1 trade start --mode paper --symbols BTC/USDT:USDT --timeframes 15m --stake 100 --leverage 1

# Operational dashboard
s1 status                        # Pretty terminal output
s1 status --json                 # JSON output for automation

# Exchange reconciliation (requires API credentials for private endpoints)
s1 exchange reconcile            # Compares local vs exchange orders/positions
s1 exchange reconcile --symbol BTC/USDT:USDT
```

## Test results

```
python3 -m pytest tests/ -q
22 passed in 1.89s
```

All existing tests pass. Manual verification confirmed:
- Live mode rejected without `--confirm-live`
- Live mode rejected with incorrect confirmation phrase
- Live mode rejected without active model, credentials, or risk profile
- Paper mode rejected without active model (correct behavior)
- `s1 status` renders dashboard with SYSTEM 1 / ACCOUNT / RISK / EXCHANGE sections
- `s1 status --json` outputs machine-readable JSON
- `s1 exchange status` connects and fetches ticker successfully
- `s1 exchange reconcile` attempts reconciliation (requires credentials for private endpoints)
- Exchange service auto-connects using config settings

## Known limitations

- Exchange private endpoints (reconcile, positions, balance, markets) require API credentials; public endpoints (ticker, markets) work without
- CCXT client session not explicitly closed after CLI commands (warning on exit); acceptable for CLI tools
- No active model in default configuration; `s1 model activate` needs a registered model artifact
- Live reconciliation loop (periodic background reconciliation) not yet implemented; currently on-demand only
- Exchange-side stop-loss verification (`verify_exchange_stops`) implemented but not integrated into live trading loop
- Graceful shutdown and crash recovery drills not yet implemented
- Testnet integration suite not yet run (requires Bybit testnet credentials)

## Remaining tasks

- Sprint 14: REST API (`s1 api serve`) + frontend
- Register and activate the calibrated `trader_s1_15m` model artifact
- Implement periodic live reconciliation background task
- Integrate exchange-side stop-loss verification into position manager
- Implement graceful shutdown with exchange-side protection preservation
- Run testnet integration tests with Bybit credentials
- Add crash recovery drill tests