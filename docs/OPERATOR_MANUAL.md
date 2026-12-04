# Operator Manual — System 1 Trading System

This manual tells you how to run the System 1 trading system.

It tells you how to start it. It tells you how to change it. It tells you how to fix common problems.

It does not tell you how the system was built. It does not mention old plans or test notes.

Read this manual before you trade. Keep it near your trading computer.

---

## What the system does

The system watches crypto trading markets. It watches perpetual futures markets.

The system has a built-in trading engine. The engine watches the market. It also looks at past trades. Then it decides what to do.

The engine can:

- Open a **long** trade. A long trade buys with the hope that the price will go up.
- Open a **short** trade. A short trade bets that the price will go down.
- Do **nothing**. Doing nothing is a safe choice. The engine may do nothing when it does not see a good chance to trade.

The engine also watches open trades. It can:

- **Hold** the trade.
- **Close** the trade.
- **Reduce** the trade. This means close part of it.
- **Increase** the trade. This means open more.

Every idea from the engine must pass a risk check. The risk check can block the idea. The engine never sends an order by itself.

## What you need

- Python 3.11 or newer.
- The trading system installed.
- The built-in trading model file.
- A local data file with trades.

## Start the system in paper mode

Paper mode is the default. Paper mode does not send real orders. It only keeps records on your computer.

Run these commands:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .

make init-db
make config-validate
make trade-start
```

Useful commands:

```bash
make status          # show the system state
make trade-status    # show the trading loop state
make pnl             # show open profit and loss
make trade-decisions SYMBOL=BTC/USDC:USDC LIMIT=20   # show recent engine decisions
make trade-list      # show all trades
make trade-stop     # stop the system
```

## Read the system status

Use these commands to check what the system is doing:

```bash
make status
make trade-status
make pnl
make trade-decisions SYMBOL=BTC/USDC:USDC LIMIT=20
```

If the system is running well, you will see heartbeat data. You will see decision counts. You will see open trades.

If you see an error, read the error text. Then check the troubleshooting table below.

## Stop the system

```bash
make trade-stop
```

Or use the command line:

```bash
s1 trade stop
```

Always stop the system before you close the program or before you do maintenance.

---

## Change the system to fit your operation

You can change the system. The changes are simple. You need to know what you want to change first.

### Change the markets and trading speed

You can set which markets the system watches. You can set the candle time. You can set the stake. You can set the leverage.

Use the make commands:

```bash
make trade-start SYMBOLS="BTC/USDC:USDC,ETH/USDC:USDC" STAKE=200 TIMEFRAMES=15m LEVERAGE=2
```

You can also set values in the config file. The config file is `config/default.yaml`.

Useful config keys:

| Key | Meaning |
| --- | --- |
| `trading.symbols` | The markets the system watches. |
| `trading.timeframes` | The candle time. |
| `trading.default_stake` | The base size of a trade. |
| `trading.leverage` | The use of leverage. |
| `paper.starting_balance` | The starting money for paper trading. |
| `risk.max_open_positions` | The most open trades allowed. |

### Change the risk limits

The risk check has limits. You can read the current limits:

```bash
s1 risk status
```

You can change some limits. To change a limit, use:

```bash
s1 risk configure
```

To undo a change you made in the database, use:

```bash
s1 risk reset-overrides
```

### Change the engine rules

The engine rules are in `config/physics.yaml`.

The system reads this file again when you save it. You can change:

- The confidence level for trading.
- The chance of a profitable trade.
- The minimum expected return.
- The minimum candle size.

### Change the confidence level

The engine gives a confidence score from 0 to 1.

The system can refuse to trade when the confidence is low.

You can set the confidence level in `config/default.yaml`:

- `system1.confidence_threshold`
- `risk.min_confidence`

### Use the kill switch

You can stop all trading at once.

```bash
s1 risk halt
```

To allow trading again:

```bash
s1 risk resume
```

---

## Run the system in live mode

Paper mode is the default. Live mode is not on by default.

Live mode sends real orders to the exchange.

To turn on live mode, you need all of the following:

1. Set the mode to `live` in the config file.
2. Start the system with `--confirm-live`.
3. Give the confirmation phrase.
4. Set your exchange keys in the environment.
5. Set your risk profile.

Example:

```bash
s1 trade start --mode live --confirm-live
```

Live mode can lose money. Only turn it on when you are ready.

Safety rules for live mode:

- Keep the risk check on.
- Do not remove the risk check.
- Do not raise the risk limits without care.
- Do not use keys that allow withdrawals.

---

## Use your own data with the built-in model

The built-in model was made from one trader's data.

It may not fit your markets. This is very important.

If you want to use your own trading data:

```bash
make calibrate
```

The command builds a new model from your data.

Then you must register the new model:

```bash
make init-db
```

Or use the model commands:

```bash
s1 model train
s1 model activate <model-name>
```

After you build a new model, test it in paper mode first.

Do not go live right away.

Past results do not mean future results will be good.

---

## Run a backtest

You can test the engine on old data.

First, get market data:

```bash
s1 data download --symbol BTC/USDC:USDC --timeframe 15m --start 2025-01-01 --end 2026-01-01
```

Then run a backtest:

```bash
s1 backtest run --model trader-s1 --symbol BTC/USDC:USDC --timeframe 15m --start 2025-01-01 --end 2026-01-01
```

Other backtest commands:

```bash
s1 backtest matrix    # test many candle times
s1 backtest forecast  # test future-like data
s1 backtest reconcile # check old trades
s1 backtest report    # write a report
s1 backtest compare  # compare runs
```

---

## Fix common problems

| You see | What it means | What to do |
| --- | --- | --- |
| `LOW_EDGE_NO_TRADE` | The engine did not see a good enough edge. Or the confidence or expected return was too low. | This is normal. The engine is being careful. |
| `WAIT_GRACE` or `WAIT_BAR` | The system is waiting after a new trade. Or it waits for a new candle. | This is normal. |
| `RISK_REJECT` | The risk check stopped the trade. | Read the reason. Change the risk limit or accept the stop. |
| `inference exceeded configured timeout` | The engine took too long. | Check the computer load. |
| `Feature version mismatch` | The model file does not match the system. | Use the same version. Or rebuild the model. |
| `CURR n/a` or zero profit on USDC pairs | Market data problem for those pairs. | Use per-symbol queries. |

---

## Safety rules

Follow these rules when you use the system:

1. The risk check can block any trade. The engine is not allowed to bypass it.
2. `DO_NOTHING` is a normal result.
3. Live mode needs three approvals. These are: the config flag, `--confirm-live`, and the confirmation phrase.
4. Live mode needs exchange keys and a risk profile.
5. The kill switch can stop all trading. Use it when you need to stop.
6. Never remove risk checks to make trades happen.

---

## Where to change what

| What you want to change | Where to change it |
| --- | --- |
| System behavior | `config/default.yaml`, profile config files, environment variables. |
| Risk limits | `config/default.yaml`, `s1 risk configure`, database overrides. |
| Engine math and gates | `config/physics.yaml`. |
| Trading model file | `models/trader_s1_15m`, `models/trader_s1_1m`, `models/trader_s1_v1`. |

---

## Stop the system

```bash
make trade-stop
```

Or:

```bash
s1 trade stop
```

---

## Final words

The system is a tool. It makes a decision. You keep the final control.

The risk check is your guard. Keep it.

Paper trading is your safe place. Use it.

The built-in model may not fit your data. Be careful when you build a new model.

Past results do not mean future results will be good.

This manual only tells you how to run and change the system. It does not give investment advice.
