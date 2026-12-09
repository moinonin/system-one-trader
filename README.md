# System 1 Trader (`trader-s1`)

A CLI-first algorithmic **perpetual-futures paper/live trading platform** with a
swappable decision engine (`trader-s1`), a hard risk gate between every decision
and every order, and DB-persisted state that survives restarts.

`trader-s1` (`v1.0.0`) is a CPU-native System 1 decision model
([spec §4.1–§4.4](docs/TRADER_ENG_SPEC.md)) distilled from **TypeSafe `Jev`
(`jev-1.14.0`)** and calibrated on `872` Binance & Bybit futures trades.
Holdout: `+9.08%` return, `80%` WR, `PF 4.27`, entry ECE `0.053`
(artifact: `models/trader_s1_15m`).

> **Safety model:** paper mode is the default and requires no credentials.
> Live mode requires three independent authorizations (config flag +
> `--confirm-live` + confirmation phrase) plus credentials and a risk profile.
> The risk engine can reject any model decision; a prediction is never an
> authorization. `DO_NOTHING` is a first-class outcome.

**Status:** platform Sprints 1–13 complete (see
[docs/SPRINTS.md](docs/SPRINTS.md)). Sprint 14 (REST API + frontend) and the
Generalization track (Sprints 15–18: onboarding/preflight, model cold start
and self-calibration, pluggable feature schemas + teacher distillation,
operational hardening) are specified there. Items marked *(planned)* below are
part of that track.

---

## Quickstart (clone → paper trading)

```bash
git clone https://github.com/moinonin/system-one-trader.git
cd system-one-trader
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .

make init-db        # create schema + register/activate trader_s1_15m
make config-validate
make trade-start    # paper loop over config/default.yaml trading.symbols (26 USDC perps, 15m)
make trade-status   # heartbeat, counters, last error
make pnl            # unrealized PnL snapshot (make pnl-watch to auto-refresh)
make trade-stop
```

No exchange keys are needed for paper mode (public market data only). For live
mode see §Live trading below.

### Bootstrap & preflight *(planned — Sprint 15)*

`s1 bootstrap` (schema + model + exchange probe + per-symbol resolution +
offline inference + latency-based timeout) and `s1 trade preflight` (runs the
risk engine against worst-case snapshots) will compress onboarding to
`s1 bootstrap && s1 trade start` and catch misconfigurations — e.g. an order
cap below the stake cap, which schema validation alone does not catch — before
any order exists.

---

## Configuration

**Precedence:** environment variables (`SYSTEM1_*`, `__` nests) → profile YAML
(`config/development|production|hyperliquid.yaml`) → `config/default.yaml` →
code defaults. Physics/SL/TP/Kelly overrides live in `config/physics.yaml` and
**hot-reload on file change** (no restart).

| File | Purpose |
| --- | --- |
| `config/default.yaml` | Everything: trading universe, stakes, risk limits, paper economics, DB path |
| `config/physics.yaml` | Runtime-tunable first-principles SL/TP/Kelly + entry gates (hot-reloaded) |
| `config/development.yaml` / `production.yaml` | Profile overlays on top of `default.yaml` |
| `config/hyperliquid.yaml` | Hyperliquid profile (wallet credentials, vault routing) — activate with `SYSTEM1_ENVIRONMENT=hyperliquid` |
| [docs/ONLINE_CALIBRATION.md](docs/ONLINE_CALIBRATION.md) | Online calibration triggers, GRG early-warning thresholds, request format, operator runbook |
| `.env` | Secrets only (`SYSTEM1_EXCHANGE__API_KEY`, `SYSTEM1_EXCHANGE__API_SECRET`, `SYSTEM1_EXCHANGE__WALLET_ADDRESS`, `SYSTEM1_EXCHANGE__PRIVATE_KEY`, `TYPESAFE_API_KEY`) — never committed |

### Exchange connections

Bybit is the `config/default.yaml` default (`exchange.name: bybit`,
`apiKey`/`apiSecret` from env). This repository's `Makefile` now defaults the
**profile** to Hyperliquid (`ENVIRONMENT ?= hyperliquid`); use
`ENVIRONMENT=development` to go back to the Bybit/development profile.

Hyperliquid does not use API keys at all: ccxt signs every request with an EVM
wallet, so the credential pair is `wallet_address` + `private_key`, and vault
trading routes through `ccxt_config.options.vaultAddress`:

```yaml
exchange:
  name: hyperliquid
  testnet: false
  wallet_address: ""    # or SYSTEM1_EXCHANGE__WALLET_ADDRESS
  private_key: ""       # or SYSTEM1_EXCHANGE__PRIVATE_KEY — never commit it
  ccxt_config:
    options:
      # Vault trading: the vault's EVM address (0x...). The UI copies it as
      # "HL:0x..." — that prefix is accepted and stripped before signing.
      vaultAddress: "0x0000000000000000000000000000000000000000"
    enableRateLimit: true
    # rateLimit is ccxt's pause between requests in MILLISECONDS; the ccxt
    # hyperliquid default (50 = 20 req/s) is right — large values slow
    # every call (market metadata loading turns into minutes).
```

```bash
make trade-start                      # Makefile default: Hyperliquid profile
make trade-start ENVIRONMENT=development   # switch back to Bybit/development
```

Credentials are only required for live mode. Paper mode needs no wallet key:
it reads Hyperliquid's public mainnet feed.

Freqtrade-style camelCase keys (`walletAddress`, `privatekey`) are accepted as
aliases. Hyperliquid perps are USDC-margined, so the default `BTC/USDC:USDC`
symbol universe carries over; the order validator rejects any configured
market the venue does not list.

**Key knobs (as currently configured):**

| Key | Value | Meaning |
| --- | --- | --- |
| `paper.starting_balance` | 100000 | Bookkeeping balance; realized PnL accrues on top |
| `risk.max_open_positions` | 26 | One slot per configured pair |
| `trading.default_stake` / `risk.max_stake_per_trade` | 3807.69 | Per-trade ceiling = `balance × 0.99 / 26`; the loop clips the model's Kelly-sized recommendation to it |
| `risk.max_total_exposure_pct` | 99 | Must accommodate every slot being open at the ceiling |
| `risk.max_order_size` | 100000 | Must be ≥ the stake ceiling or entries die on `ORDER_SIZE_EXCEEDS_LIMIT` |
| `risk.min_confidence` / `system1.confidence_threshold` | 0.15 | Risk-engine gate / model-level abstention gate; keep at the deployed artifact's manifest `entry_conf_threshold` |
| `config/physics.yaml entry.*` | overrides null | Model-level entry gates: null = the deployed artifact's own manifest-calibrated thresholds govern |

**Two things that bite new users:**

1. **Risk overrides live in the DB, not just YAML.** `s1 risk configure` pins
   fields into `system_config['risk.limits.overrides']`; pinned fields shadow
   `config/default.yaml` on every loop iteration. Check `s1 risk status`,
   release with `s1 risk reset-overrides`, and use `s1 config effective`
   *(planned, Sprint 15)* to see each value's source.
2. **Bybit USDC-margined perps use legacy ids** (`ETC/USDC:USDC` → `ETCPERP`).
   They are invisible to the bulk v5 tickers endpoint — the trading loop
   handles this via ccxt unified symbols; `scripts/check_open_profit.py`
   resolves them explicitly and falls back to the loop's stored mark
   (`unrealized_profit`) when no live price resolves.

---

## The model & calibration

**Shipped artifact provenance:** `models/trader_s1_15m` is calibrated on the
operator's Oct–Nov 2026 ledger with a fitted `directional_logit_bias` — treat
it as a demonstration of the machinery, not a transferable edge. The
Generalization track adds provenance banners, a zero-bias shipped policy, and
a cold-start mode *(planned, Sprint 16)*.

**Teacher & distillation:** soft labels come from the TypeSafe Jev teacher
(`trader_s1/jev_teacher.py` → `POST {base}/v1/systemone`), blended 45 % teacher
/ 55 % realized outcomes. Credentials for calibration:

```bash
# .env (never committed)
TYPESAFE_API_KEY=...            # legacy key name, still honoured
SYSTEM1_TEACHER__API_KEY=...    # planned typed settings (Sprint 17)
SYSTEMONE_BASE_URL=https://api.typesafe.ai   # optional override
```

**Calibrate from your own ledger** (Freqtrade-format SQLite; the corpus in
`docs/tradesv3*.sqlite` is the operator's example data):

```bash
python3 scripts/build_and_calibrate_s1.py --timeframe 15
# planned CLI wrapper with sample-count gates, teacher flags, cost estimate,
# and resumable distillation cache: s1 model calibrate --from-ledger ... (Sprint 16/17)
```

Point-in-time discipline is non-negotiable: features come strictly from closed
bars (`filter_closed_bars` / `resample_ohlcv`); poll every 1 m for execution,
but feed closed 15 m structure to the model. The whole-hold excursion variant
(`max_rate`/`min_rate`) is **lookahead leakage** — falsified in
`rosolver_study/candle_height_expret_gate/reports/REBUTTAL.md`.

**Python API:**

```python
from trader_s1 import SystemOneTraderModel, filter_closed_bars, resample_ohlcv

model = SystemOneTraderModel.load("models/trader_s1_15m")
bars_15m = filter_closed_bars(raw_15m_klines, timeframe_mins=15)
# or: bars_15m = resample_ohlcv(raw_1m_klines, target_mins=15)

entry = model.evaluate_entry(
    symbol="BTC/USDT:USDT", timeframe="15m", ohlcv=bars_15m,
    base_stake=100.0, default_leverage=1.0,
)
pos = model.evaluate_position(
    trade_id="trade-001", symbol="BTC/USDT:USDT", ohlcv=bars_15m,
    position_state={
        "is_short": 0.0,
        "unrealized_pnl_pct": live_upnl_pct,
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

First-principles excursion & Kelly laws (`trader_s1/physics.py`,
`rosolver_study/`) are dimensionally verified (`rosolver v0.2.0`) and
Huber-calibrated: `S_mae = 0.7921 A_atr √(sigma_hr τ_hr) + 12.9841 F_fee`,
`G_mfe = 2.0084 A_atr √(sigma_hr τ_hr) + 14.5592 F_fee`, saturating envelope
`0.0757 W_stake (1 − exp(−1.0231 σ τ))`, volatility/drawdown-damped fractional
Kelly verified via DOP853/Radau stiff ODE solvers.

---

## CLI & Make reference

CLI groups: `status`, `config`, `db`, `exchange`, `stream`, `data`, `model`,
`trade`, `order`, `backtest`, `portfolio`, `risk` (+ planned `bootstrap`,
`doctor`, `features`, `teacher`, `notify` — see
[docs/SPRINTS.md](docs/SPRINTS.md) §4). Full command table with sprint
ownership lives in `docs/SPRINTS.md`.

Reporting commands (`trade list/decisions/status`, `risk status/locks`,
`portfolio status/equity/exposure/performance`, `order list/status`) render
readable terminal tables by default (Sprint 19, `docs/reporting.md`); pass
`--format json|csv` for machine-readable output, or use the Makefile variable:
`make trade-list FORMAT=csv`.

```bash
make trade-start     SYMBOLS="BTC/USDC:USDC,ETH/USDC:USDC" STAKE=200 REPORT_INTERVAL=15
make trade-status | trade-stop | trade-list | trade-open | trade-decisions SYMBOL=X LIMIT=20
make status | config-show | config-validate | pnl | pnl-watch
make init-db | archive-db | clean-db | calibrate | infer | test
```

`make clean-db` is a *checked* wipe (`scripts/clean_db.py`): stops the trader
via its persisted PID and refuses to delete anything if it cannot be stopped;
deletes `data/system1.db` + WAL/SHM; rebuilds the schema, registers and
activates the artifact; verifies the core tables are empty. It does **not**
restart the trader — `make archive-db` first if the history matters.

`data/system1.db` is runtime state and **not** tracked in git (rebuild with
`make init-db`; archive with `make archive-db`).

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `CURR n/a`, PnL +0.0000 in `make pnl` on USDC pairs | Bulk v5 tickers exclude USDC `XPERP` contracts | Fixed 2026-12-03 (per-symbol query + stored-mark fallback); update your checkout |
| `ExchangeError: bybit GET .../kline` in `s1 trade status` | Transient exchange/API error | Loop retries next poll; watch `errors` counter; persistent per-symbol failures → pair-lock *(planned, Sprint 18)* |
| `LOW_EDGE_NO_TRADE` in decision reasons | Abstained on conviction/edge thresholds (confidence or expected-return gate) — not pair locks, loss streaks, or p_prof | Expected baseline; see `trader_s1/model.py::_entry_reason_codes` |
| `WAIT_GRACE` / `WAIT_BAR` position status | Position Head runs once per closed bar after the 15 m grace window | Normal; SL/TP still monitored every poll |
| `RISK_REJECT(<CODE>)` on a signal | Risk engine rejected (see `src/system1/risk/engine.py` REASON_MAP) | Tune the named limit or accept the veto |
| `inference exceeded configured timeout` | CPU contention | `system1.inference_timeout_ms` (default 1000 ms); measured-latency sizing lands in `s1 bootstrap` *(Sprint 15)* |
| Feature/artifact `feature_version` mismatch | Artifact schema ≠ platform schema | Hard error by design; recalibrate or match versions |
| Edits to `risk.*` in YAML have no effect | Field pinned by `s1 risk configure` | `s1 risk reset-overrides --field <name>` |

---

## Repository map

```
trader_s1/            # System 1 model: contracts, features, model, physics, jev_teacher
src/system1/          # Platform: cli/, core/, exchange/, market_data/, features/,
                      #           models/, risk/, execution/, backtesting/,
                      #           persistence/, services/
config/               # default.yaml, profiles, physics.yaml (hot-reload)
models/               # trader_s1_15m (recommended), _1m, _v1 artifacts
docs/                 # TRADER_ENG_SPEC.md (source of truth), SPRINTS.md (this
                      #   repo's contract + Generalization track), reports/, notes/
rosolver_study/       # First-principles calibration evidence
scripts/              # build_and_calibrate_s1, check_open_profit, clean_db, ...
tests/                # model, unit, cli suites (79 passing)
```

## Roadmap

- **Sprint 19 (shipped)** — Reporting & observability: unified
  `--format table|json|csv` output rendering across the CLI
  ([docs/reporting.md](docs/reporting.md)).
- **Sprint 20 (next)** — Backtesting replay & reconciliation: the forecast
  engine is built *backwards* — first it must replay the trader's own ledger
  and reproduce the recorded net PnL to the cent (Tier A), then it forecasts
  with calibrated costs and statistical tolerance bands (Tier B). Freqtrade
  ledgers are a first-class input.
- **Sprint 14** — REST API (`/api/v1`) + frontend.
- **Sprints 15–18** — the Generalization track in
  [docs/SPRINTS.md](docs/SPRINTS.md): onboarding/preflight/configuration-truth;
  model provenance, cold start, and self-calibration from your own ledger;
  **pluggable feature schemas** (change the shape of the inputs to fit your
  model) + **TypeSafe Jev teacher distillation** with cost-aware, resumable
  runs; funding accrual, per-symbol circuit breakers, resolved-symbol
  persistence, and notifications.
- Open decisions (feature-schema format, teacher credential naming, artifact
  bias policy, repo slimming) are tracked in `docs/SPRINTS.md` §8.

## Disclaimer

This software is for research and paper trading. Futures trading involves
substantial risk of loss. The shipped model artifact is a demonstration
calibrated on one operator's book — it is not investment advice, and past
performance does not generalize.
