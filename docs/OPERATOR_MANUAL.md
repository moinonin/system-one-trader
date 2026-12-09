# Operator Manual — System 1 Trading System

This manual tells you how to run the System 1 trading system. It tells you
how to start it, how to watch it, how to change it, and how to fix common
problems.

This manual does not explain how the system was built. It does not give
investment advice.

Read this manual before you trade. Keep the system in paper mode until you
trust your setup.

---

## 1. How the system works

The system runs a trading loop. Each loop cycle:

1. It reads the latest price candles for the markets you selected.
2. It gives the candles to the trading model. The model returns a decision.
3. The decision goes through a risk check. The risk check can block the
   decision.
4. If the decision passes, the system records the trade in its local
   database.

The model can make these entry decisions:

| Decision | Meaning |
| --- | --- |
| `LONG` | Buy. The model thinks the price will go up. |
| `SHORT` | Sell. The model thinks the price will go down. |
| `DO_NOTHING` | Stay out. This is a normal and frequent result. |

For an open trade, the model can:

| Decision | Meaning |
| --- | --- |
| `HOLD` | Keep the trade open. |
| `CLOSE` | Close the trade now. |
| `INCREASE_POSITION` | Add to the trade. The risk check limits this. |
| `REDUCE_POSITION` | Close part of the trade. |

The risk engine checks every decision. It enforces position count, stake
size, exposure, and confidence limits. The trading loop cannot bypass it.

---

## 2. Install and start

You need Python 3.11 or newer. Run these commands from the project folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
make init-db            # create the local database
make config-validate    # check your configuration
make trade-start        # start the loop in paper mode
```

Paper mode is the default. Paper mode does not send real orders. It records
trades in `data/system1.db` on your computer.

The loop runs in your terminal. To stop it, press `Ctrl+C`, or run
`make trade-stop` from another terminal.

---

## 3. Watch the system

Run these commands while the loop runs.

```bash
make status             # overall dashboard: system, account, risk
make trade-status       # loop state: PID, heartbeat, last errors
make pnl                # open profit and loss, per trade
make trade-list         # all recorded trades
make trade-decisions SYMBOL=BTC/USDC:USDC LIMIT=20   # recent decisions
```

The portfolio commands show the account history:

```bash
s1 portfolio status     # account balance and open positions
s1 portfolio equity     # equity curve, one point per closed trade
s1 portfolio performance # win rate, profit factor, drawdown
s1 portfolio exposure   # exposure by market
```

The `trade list` and `trade decisions` commands print a summary line above
the table. The summary shows total profit and the count of long, short, open,
and closed trades.

To look at single trades or decisions in a script, add `--format json` or
`--format csv`. The default table format is for reading, not for parsing.

---

## 4. Stop and control the system

```bash
make trade-stop         # stop the loop
s1 trade stop           # same, direct command
s1 risk halt            # kill switch: block all new entries
s1 risk resume          # release the kill switch
s1 risk lock SYMBOL=BTC/USDC:USDC      # block entries for one market
s1 risk unlock SYMBOL=BTC/USDC:USDC    # release the market
s1 risk locks           # list active blocks
```

Stop the loop before you close the terminal, before maintenance, and before
you change configuration files.

---

## 5. Change the setup to fit your operation

### 5.1 Markets, stake, and leverage

You can set values when you start the loop:

```bash
make trade-start SYMBOLS="BTC/USDC:USDC,ETH/USDC:USDC" STAKE=200 LEVERAGE=2
```

Or set them in `config/default.yaml`. The loop reads this file at start:

| Key | Meaning |
| --- | --- |
| `trading.symbols` | The markets to trade. |
| `trading.timeframes` | The candle interval (default `15m`). |
| `trading.default_stake` | Base stake per trade. |
| `trading.default_leverage` | Leverage for new trades. |
| `trading.max_open_positions` | Maximum open trades at the same time. |
| `paper.starting_balance` | Starting balance for paper trading. |

One market can hold one trade slot at a time. With 26 markets and a 3807.69
stake, the system can use most of a 100000 balance.

### 5.2 Fees

The taker fee is a decimal ratio. `0.00055` means 5.5 basis points, one way,
per fill. A trade pays it on entry and again on exit. Slippage sits inside
the fill prices.

The cost model must stay the same in three files: `config/default.yaml`,
`config/physics.yaml`, and the calibration script. If your exchange fee is
different, change it in all three places, then calibrate a new model. Old
models were trained with the old costs and do not adjust by themselves.

### 5.3 Risk limits

```bash
s1 risk status          # show the active limits
s1 risk configure       # change a limit; the value stays pinned
s1 risk reset-overrides # release pinned values; the config file applies again
```

Limits have order rules. The system rejects a configuration that breaks them:

- `max_order_size` must be greater than or equal to `max_stake_per_trade`.
- `max_stake_per_trade` must be greater than or equal to
  `trading.default_stake`.
- Total exposure must cover `max_open_positions` times the stake.

A pinned value from `risk configure` overrides the config file on every loop
cycle. After you edit `config/default.yaml`, run `s1 risk status` to confirm
which values are active. Use `s1 risk reset-overrides` if a pinned value
blocks your change.

### 5.4 Model gates

The model gates live in `config/physics.yaml`. The loop reloads this file
when you save it — you do not need to restart. You can change:

| Key | Meaning |
| --- | --- |
| `entry.conf_threshold_override` | Minimum model confidence for a new trade. `null` (the default) uses the deployed artifact's own calibrated threshold — only override it for a deliberate, temporary experiment via `TRADER_S1_PHYSICS_CONFIG`. |
| `entry.min_prob_profitable_override` | Minimum probability of a profitable trade. `null` uses the artifact's calibrated value. |
| `entry.min_expected_return_override` | Minimum expected return. `null` uses the artifact's calibrated value. |
| `entry.directional_logit_bias` | A long/short balance adjustment. |

A pinned number here shadows whichever model is deployed and goes stale on
the next model swap: in December 2026 a confidence gate calibrated for one
head vetoed every entry of the next head for ~38 hours before anyone noticed.
Leave the three overrides `null` unless you are running a controlled
experiment, and re-check them after every model change.

Be careful with `directional_logit_bias`. It was fitted to the data that
trained the current model. If your markets trade long and short equally,
`0.0` is the honest value. Change it only with a reason from your own data.

A higher confidence threshold means fewer trades. A lower threshold means
more trades and more risk. Change one value at a time and watch the result
for at least a day of paper trading.

### 5.5 Confidence threshold (engine side)

`config/default.yaml` has a second gate, `system1.confidence_threshold`
(next to `risk.min_confidence`). The risk engine refuses entries below it.
Keep the two thresholds consistent; the model gate decides what the model
suggests, the risk gate decides what the system accepts.

### 5.6 Connect to Hyperliquid

Hyperliquid does not use an API key and secret. Every request is signed with
an EVM wallet: a wallet address and the matching private key. If you trade
on behalf of a vault, the private key belongs to the agent wallet you
registered with the vault, and the vault address tells the exchange which
vault holds the position.

The file `config/hyperliquid.yaml` holds this setup. Put the secrets in your
environment, not in the file:

```bash
export SYSTEM1_EXCHANGE__WALLET_ADDRESS=0x...
export SYSTEM1_EXCHANGE__PRIVATE_KEY=***
```

You may also write `wallet_address` and `private_key` directly into
`config/hyperliquid.yaml` — keep that copy out of git if you do. The
camelCase spellings (`walletAddress`, `privatekey`) are accepted too.

Start the loop with the Hyperliquid profile. The repository `Makefile` now
defaults to it (`ENVIRONMENT ?= hyperliquid`):

```bash
make trade-start
# switch back to the Bybit/development profile:
make trade-start ENVIRONMENT=development
```

The direct CLI equivalent is `SYSTEM1_ENVIRONMENT=hyperliquid s1 trade start`.
Paper mode needs no wallet credentials: it uses Hyperliquid's public mainnet
feed.

To trade on behalf of a vault, open `config/hyperliquid.yaml`, uncomment the
`vaultAddress` line under `ccxt_config.options`, and set it to the vault's
address. The Hyperliquid interface shows vault addresses as `HL:0x...` — both
that form and the bare `0x...` address are accepted (the `HL:` prefix is
stripped before signing). Without a vault address, the wallet trades for
itself.

What to know:

- `testnet: true` switches to the Hyperliquid test network. Testnet needs
  its own wallet, its own private key, and test funds.
- `rateLimit` in `ccxt_config` is the pause between requests in
  milliseconds. The built-in default (50) matches the exchange's public
  limit of 20 requests per second. A large value makes everything slow —
  loading the market list can take minutes.
- The default market list (`BTC/USDC:USDC` and friends) is USDC-quoted, and
  Hyperliquid quotes its perps in USDC too, so the same names work. A market
  the exchange does not list is rejected before any order.
- API keys do nothing on Hyperliquid. Live mode asks for the wallet address
  and private key instead of `SYSTEM1_EXCHANGE__API_KEY`/`API_SECRET`.
- A `vaultAddress` must be an address, not a vault name. A name (something
  that is not a `0x` address after the optional `HL:` prefix) is rejected at
  startup instead of failing mid-order.

---

### 5.7 Online calibration

The loop scores every closed trade and emits a recalibration request when
entry calibration or GRG structural health degrades. It never retrains or
changes parameters by itself.

Triggers, thresholds, request format, and the operator runbook:
[docs/ONLINE_CALIBRATION.md](ONLINE_CALIBRATION.md).

---

## 6. Backtest before you trust

A backtest replays the model on old price data. It shows how the system
would have traded. It does not promise the same result in the future.

### 6.1 Get market data

```bash
s1 data download --symbol BTC/USDC:USDC --timeframe 15m \
    --start 2025-01-01 --end 2026-01-01
s1 data status          # what is stored
s1 data validate        # check for gaps and bad candles
```

Data files are stored locally and are not part of the code.

### 6.2 Run a backtest

```bash
s1 backtest run --model trader-s1 --symbol BTC/USDC:USDC --timeframe 15m \
    --start 2025-01-01 --end 2026-01-01 --stake 100 --leverage 1
```

The `--model` value is the registry name (`trader-s1`). Run
`s1 model list` to see the registered names.

The engine feeds the model the same amount of history the live loop feeds
(120 candles). A backtest month over many markets runs in minutes.

### 6.3 Multi-market forecast

```bash
s1 backtest forecast --model trader-s1 --symbols BTC/USDC:USDC,ETH/USDC:USDC \
    --timeframe 15m --start 2026-11-04 --end 2026-12-04 --stake 3807.69
```

This replays all listed markets together, with position limits, fees, and
optional funding. The report shows trades, win rate, profit factor, and
drawdown, with a bootstrap confidence interval. The report is an in-sample
result: the model saw this data during training. Treat it as a sanity check,
not as a profit forecast.

### 6.4 Compare models over the same window

To compare several model files on the same markets and window:

```bash
.venv/bin/python scripts/run_model_comparison.py \
    --start 2026-11-04 --end 2026-12-04
```

The script loads each model in `models/`, runs the same multi-market
backtest, and prints one comparison table. Edit the `MODELS` list at the top
of the script to change which models take part.

---

## 7. Build your own model

This section is important. The model shipped with the system was calibrated
on one operator's recorded trades. It may not fit your markets, your fees, or
your risk. The system gives you tools to calibrate a model on your own data,
but your data must be complete and correct before you trust any result.

### 7.1 The decision payload: what goes in, what comes out

The trading loop and the model talk through two fixed messages. Any model
that speaks these messages works with the system.

The loop gives the model this input for an entry decision:

| Input | Content |
| --- | --- |
| `symbol`, `timeframe` | Which market, which candle interval. |
| `ohlcv` | The last ~120 closed candles. Each candle is `[timestamp, open, high, low, close, volume]`. Closed candles only — the current bar is not visible. |
| `context` | The candle interval in minutes. |
| `base_stake`, `default_leverage` | Your configured trade size and leverage. |

From these candles the model builds 33 numbers before it decides: price
returns over the last 1, 3, 6, 12, and 24 bars; trend gaps and spread;
RSI; Bollinger position and width; ATR; realized volatility; candle shape
(range, body, wicks); volume level, ratio, and imbalance; and a trend
efficiency measure. Together with 12 history numbers (win rates by market
and direction, average profit, profit factor, recent drawdown, consecutive
losses, trade frequency, slippage, active blocks), these form the entry
feature vector.

The model returns an entry decision with these fields:

| Field | Allowed range | Meaning |
| --- | --- | --- |
| `action` | `GO_LONG`, `GO_SHORT`, `DO_NOTHING` | The entry choice. |
| `confidence` | 0 to 1 | How sure the model is. |
| `probability_profitable` | 0 to 1 | Estimated chance of a profitable trade. |
| `expected_return` | any | Estimated net return per unit of stake. |
| `estimated_risk` | 0 or more | Estimated loss risk. |
| `recommended_stake` | 0 or more | Suggested trade size. |
| `recommended_leverage` | 1 to 50 | Suggested leverage. |
| `recommended_stop_loss` | 0.0005 to 0.50 | Suggested stop distance (decimal ratio). |
| `recommended_take_profit` | 0.0005 to 1.00 | Suggested target distance (decimal ratio). |
| `action_probabilities` | three values, sum to 1 | The raw class probabilities. |
| `reason_codes` | list of short strings | Why the model chose this. |

The system rejects a decision with a value outside its range. The loop then
applies its own gates (section 5.4) and the risk engine before any trade.

For an open trade, the loop gives the model the same candles plus the state
of the trade: direction, unrealized profit, the best and worst price reached
since entry, how much of that best price was given back, elapsed time and
bars, distance to the stop, leverage, entry slippage, and fill ratio. That
makes 44 numbers. The model returns a position decision:

| Field | Allowed range | Meaning |
| --- | --- | --- |
| `action` | `HOLD`, `EXIT`, `REDUCE_POSITION`, `INCREASE_POSITION` | The management choice. |
| `confidence` | 0 to 1 | How sure the model is. |
| `expected_remaining_return` | any | Estimated return from here to the exit. |
| `recommended_stop_loss`, `recommended_take_profit` | as above | Updated suggestions. |

### 7.2 The generic workflow

The same workflow applies to any data source. Each step has a tool:

1. **Collect trades.** Record them with the loop, or import an export
   (section 7.5). The result is a SQLite ledger: one row per trade with
   entry and exit price, side, fees, and the highest and lowest price
   reached while the trade was open.
2. **Check the data.** Fees are decimal ratios — `0.00055` is 5.5 basis
   points, `0.005` is 50 basis points. A wrong fee in the source flips every
   conclusion. Count wins, losses, longs, and shorts. A corpus that is
   mostly losses teaches the model to refuse trades.
3. **Reconcile to the cent** (section 7.6). Do not continue with a failing
   ledger.
4. **Label the entries.** Two label styles exist. Outcome labels mark each
   entry by its final result — simple, but the label then contains the exit
   policy, not the entry quality. Path labels (`--entry-label mfe`) mark
   each entry by whether the price reached a profit barrier before a loss
   barrier. Path labels separate entry quality from exit policy. The
   highest and lowest prices are label inputs only — they never enter the
   features, because they are not known at decision time.
5. **Add teacher judgments (optional).** Section 7.3.
6. **Train and calibrate.** The script trains three parts: an entry head
   (long / short / do nothing), a position head (hold / exit / reduce /
   increase), and an expected-return estimate. It then calibrates the
   probabilities on a validation slice and tunes the gate thresholds.
7. **Holdout test.** The script holds back the newest trades and reports
   two results: the path-scored result and the realized result. Read the
   realized one — it is scored against what the trades actually paid, so it
   cannot fool itself with the labels it was trained on.
8. **Compare before you switch** (section 7.8).
9. **Paper trade for at least a week.** Then activate.

### 7.3 The teacher-student step (Jev)

The calibration can use a large reasoning model as a teacher while the
small fast model the loop runs is the student. The recommended teacher is
**Jev** (`jev-latest`, the TypeSafe API).

How it works:

1. For each training example, the calibration sends the example's market
   state and history to the Jev API and asks two questions. For entries:
   "which action — long, short, or stay out" and "would this trade be
   profitable after costs". For open positions: "which action — hold, exit,
   reduce, increase" and "would holding from here add profit".
2. Jev answers with probabilities, not a single answer. A hard label says
   win or lose. Jev says "68% long, 21% stay out, 11% short". These soft
   judgments carry more information per example than a 0/1 outcome.
3. The calibration queries the API for part of the corpus, then fits a
   surrogate that predicts Jev's judgment from the features. The surrogate
   gives every training row a teacher opinion, so you do not pay for an API
   call per row.
4. The student trains on a blend of both signals: **45% teacher judgment +
   55% realized outcome**, for each head separately. The realized outcome
   keeps the student honest to what actually paid. The teacher adds graded
   nuance where 0/1 labels are noisy — especially for staying out, where
   the ledger alone cannot say how good the refused trades would have been.

What you need:

- `TYPESAFE_API_KEY` in your `.env` file (and optionally
  `SYSTEMONE_BASE_URL`). The calibration reads them; nothing else does. The
  running loop never calls the API — teacher judgments are baked in at
  training time.
- At least 20 judged examples per head for the blend to start. Below that,
  the script falls back to realized outcomes only, automatically.

When to use the teacher:

- Use Jev when your corpus is small, lopsided, or comes from a single exit
  policy (then the outcome labels reflect the policy, and the teacher adds
  what the policy hid).
- Skip it with `--no-teacher` when your corpus is large, clean, and
  balanced. The offline run is free, faster, and fully repeatable, and on
  such data the outcomes carry the signal by themselves.

### 7.4 What the calibration needs

`make calibrate` runs `scripts/build_and_calibrate_s1.py`. It reads a
SQLite trade ledger — a table of recorded trades with entry price, exit
price, side, fees, and hold path extremes. The default configuration points
at the operator's own ledger. You must point it at yours, or at a ledger you
built from an export (next section).

Before you calibrate:

1. Check the fee values in your data. Fees are decimal ratios. A value of
   `0.005` in a trades table is 50 basis points — a wrong fee flips every
   conclusion.
2. Check the trade count and the balance of wins, losses, longs, and shorts.
   A corpus that is mostly losses will teach the model to refuse trades.
3. Reconcile the ledger first (next section).

### 7.5 Import a Freqtrade backtest export

If you have a Freqtrade backtest result (ZIP or JSON), convert it to the
SQLite ledger format:

```bash
.venv/bin/python scripts/reconstruct_ft_backtest.py \
    --source backtest-result.zip \
    --out data/ledgers/my_corpus.sqlite \
    --strategy MyStrategy \
    --exit-reason trailing_stop_loss \
    --fee 0.00055 \
    --timeframe 15m
```

Notes:

- `--fee` is per side, as a decimal ratio. Set your real fee. The tool
  re-derives the net result from the gross prices with your fee.
- `--exit-reason` selects which trades to keep. You can repeat the flag.
- `--timeframe` must match the candle interval the strategy traded. The
  export does not record it.

### 7.6 Reconcile the ledger

Always check the ledger before you calibrate:

```bash
s1 backtest reconcile --ledger data/ledgers/my_corpus.sqlite
```

This replays every recorded trade and compares the computed net result with
the recorded one. The check must pass to the cent. If it fails, the ledger
has bad rows — fix the data, not the check.

### 7.7 Calibrate

```bash
.venv/bin/python scripts/build_and_calibrate_s1.py \
    --corpus my_corpus --timeframe 15 --no-teacher \
    --entry-label mfe --tp-barrier 0.02 --sl-barrier 0.02 \
    --output-dir models/my_model
```

What the options mean:

| Option | Meaning |
| --- | --- |
| `--corpus` | The registered data source to train on. |
| `--entry-label mfe` | Label entries by the best price the trade reached (path labels), not by the final result. Use with `--tp-barrier` and `--sl-barrier`. |
| `--tp-barrier` / `--sl-barrier` | Profit and loss barriers for the path labels (decimal ratios; `0.02` = 2%). |
| `--no-teacher` | Skip the external teacher step. The calibration then needs no API access. |
| `--output-dir` | Where the new model files are written. |

The run prints calibration quality (calibration error per head) and a
holdout test. Read the holdout result with both metrics it prints: the
path-scored result and the realized result. The realized result is the
honest one.

### 7.8 Register, compare, activate

```bash
s1 model list                     # see registered models
s1 model inspect <model-name>     # see a model's training report
s1 model activate <model-name>    # make a model active for trading
s1 model rollback                 # go back to the previous model
```

Before you activate a new model:

1. Run the comparison script (section 6.4) with the new model against the
   current one.
2. Run the live-trade replay to see how the new model would have handled
   the trades the system actually made:

   ```bash
   .venv/bin/python scripts/experiment_live_trades.py \
       --model models/my_model
   ```

   This checks two things: would the new model have taken the same entries,
   and would its exit choices have beaten the recorded ones.
3. Run paper mode for at least a week with the new model.
4. Only then activate.

An experimental model that skips almost all trades is telling you it does
not recognize your market. Do not force it with lower gates until you have
checked the data.

### 7.9 Write your own model implementation

You are not limited to the shipped model. The system accepts any model that
implements the two decision methods. This is how you adapt the system to
your own approach:

1. Subclass `System1Model` from `src/system1/models/base.py`. Give it three
   attributes: `name`, `version`, `feature_version`.
2. Implement `evaluate_entry` and `evaluate_position`. The signatures below
   are the whole contract:

   ```python
   def evaluate_entry(self, *, symbol, timeframe, ohlcv, context=None,
                      base_stake=100.0, default_leverage=1.0) -> EntryDecision

   def evaluate_position(self, *, trade_id, symbol, ohlcv, position_state,
                         context=None, timeframe="15m") -> PositionDecision
   ```

3. Return the contract dataclasses from `src/system1/models/contracts.py`
   with every field in its allowed range (section 7.1). The system
   validates each decision and rejects a bad one.
4. Keep the model point-in-time: read only closed candles and the given
   trade state. Never read future prices or trade results.
5. Keep it fast. One call must finish in under one second. A slower call is
   skipped and the loop continues without a trade.
6. Package it, register it, and test it the same way as a calibrated model
   (sections 7.7 and 7.8). The comparison script and the live-trade replay
   work with any model that follows this contract.

You can reuse the shipped parts when you build your own: the feature list
lives in `trader_s1/features.py`, the decision contracts in
`trader_s1/contracts.py`, and the calibration pipeline in
`scripts/build_and_calibrate_s1.py`. A common path is to keep the feature
pipeline and replace one head, or to retrain on your own ledger with your
own label rule.

---

## 8. Fix common problems

| You see | What it means | What to do |
| --- | --- | --- |
| `LOW_EDGE_NO_TRADE` | The model saw no trade that passed the gates. | Normal. The system stays out. |
| `WAIT_GRACE`, `WAIT_BAR` | The loop is waiting after entry, or for the next candle. | Normal. |
| `RISK_REJECT(<code>)` | The risk engine blocked the trade. | Read the code. Check `s1 risk status`. Change the limit or accept the block. |
| `inference exceeded configured timeout` | One model call was too slow. | The loop skips that bar and continues. Check computer load. |
| Feature version mismatch on load | The model files do not match the code. | Rebuild the model with the calibration script, or restore the matching model files. |
| Backtest finds no candles | Data not downloaded for the window. | Run `s1 data download` for each market and the same timeframe. |
| Reconcile fails on a ledger | The ledger has bad rows or a wrong fee. | Fix the source data. Do not change the check. |
| New model takes zero trades | Gates too strict for this data, or the model was trained on different market behavior. | Check the holdout report. Compare on the same window before you lower gates. |

---

## 9. Safety rules

1. The risk engine can block any trade. Do not remove it.
2. `DO_NOTHING` is a normal model result. Do not tune the system until it
   trades constantly.
3. Live mode needs three approvals: the config flag, `--confirm-live`, and
   the confirmation phrase. Paper mode is the default.
4. Use exchange keys without withdrawal permission. On Hyperliquid, sign with
   an agent (API) wallet key — not the master wallet's private key.
5. The kill switch (`s1 risk halt`) stops all new entries at once. Use it
   when you need to stop.
6. After any configuration change, run paper mode before live mode.
7. Past results do not promise future results.

---

## 10. Where to change what

| What you want to change | Where |
| --- | --- |
| Markets, stake, leverage, position count | `config/default.yaml` (`trading:` section) or `make trade-start` flags. |
| Risk limits | `s1 risk configure` (pinned) or `config/default.yaml` (`risk:` section). |
| Model gates (confidence, expected return) | `config/physics.yaml` (`entry:` section). Reloads on save. |
| Fees | `config/default.yaml`, `config/physics.yaml`, and the calibration script. Change all three. |
| Which model trades | `s1 model activate <name>`, or `system1.model` in `config/default.yaml`. |
| Kill switch and market blocks | `s1 risk halt` / `resume`, `s1 risk lock` / `unlock`. |

---

## 11. Operator tools in `scripts/`

These tools answer operator questions. They print results to the terminal.
They do not change the trading loop or its database.

| Tool | Question it answers |
| --- | --- |
| `scripts/reconstruct_ft_backtest.py` | How do I turn a Freqtrade export into a ledger I can calibrate on? |
| `scripts/run_model_comparison.py` | Which model would have traded my markets best over a window? |
| `scripts/experiment_live_trades.py` | Would a candidate model have taken and exited the trades the loop actually made? |
| `scripts/experiment_s1_exits.py` | Which exit rule would have captured the most from a recorded corpus? |
| `scripts/build_and_calibrate_s1.py` | How do I build and test a new model from a ledger? |

Run them with the project Python: `.venv/bin/python scripts/<tool> --help`.
Each tool prints its options.

---

## 12. Final words

The system is a tool. It makes decisions. You keep control.

The risk engine is your guard. Keep it on. Paper mode is your safe place.
Use it before every real change.

The built-in model was trained on one operator's data. Test it on your own
markets before you trust it. Calibrate on your own data when you can, and
reconcile that data before you calibrate.

This manual tells you how to run and change the system. It does not tell you
what to trade, and it does not promise profits.
