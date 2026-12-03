"""Trade CLI commands (Sprints 6, 10, 12)."""
from __future__ import annotations

import asyncio
import json
import uuid
from decimal import Decimal

import typer

from system1.services import ExchangeService, ModelService, TradingService
from system1.core.settings import load_settings
from system1.cli.output import emit, output_format_option, render
from system1.models import ModelUnavailable
from system1.persistence.database import build_database
from system1.persistence.repositories.decision_repository import DecisionRepository
from system1.persistence.repositories.order_repository import OrderRepository
from system1.persistence.repositories.trade_repository import TradeRepository

app = typer.Typer(help="Trading operations.")

# docs/reporting.md §4: concise, ranked columns; internal ids stay out of the
# default table view (still present in `--format json` payloads).
TRADE_LIST_COLUMNS = [
    "symbol", "side", "is_open", "entry_price", "exit_price", "quantity",
    "stake_amount", "realized_profit", "fees", "timeframe", "exit_reason",
]
DECISION_COLUMNS = [
    "timestamp", "symbol", "timeframe", "action", "decision_type",
    "confidence", "expected_return",
]


def _trade_summary(rows: list[dict]) -> str:
    """Summary header for the trade table (docs/reporting.md §4): total profit
    plus long/short counts with open/closed splits, over the listed rows."""
    def _num(row: dict, key: str) -> float:
        try:
            return float(row.get(key) or 0)
        except (TypeError, ValueError):
            return 0.0

    total = sum(_num(t, "realized_profit") for t in rows)
    longs = [t for t in rows if str(t.get("side", "")).lower() == "long"]
    shorts = [t for t in rows if str(t.get("side", "")).lower() == "short"]
    open_long = sum(1 for t in longs if t.get("is_open"))
    open_short = sum(1 for t in shorts if t.get("is_open"))
    return " | ".join(
        [
            f"Trades {len(rows)}",
            f"Total Profit {total:+,.4f}",
            f"Long {len(longs)} (open {open_long}, closed {len(longs) - open_long})",
            f"Short {len(shorts)} (open {open_short}, closed {len(shorts) - open_short})",
        ]
    )


def _run_async(coro):
    return asyncio.run(coro)


def _resolve_base_stake(stake_arg: float | None, settings) -> float:
    """Base stake for the trading loop: explicit ``--stake`` wins, otherwise
    ``trading.default_stake`` from config.  The loop clips the model's Kelly
    recommendation to this value, so it is the effective per-trade ceiling."""
    if stake_arg is not None:
        return float(stake_arg)
    return float(settings.trading.default_stake)


async def _last_price(symbol: str) -> Decimal:
    exchange = ExchangeService()
    await exchange.connect(testnet=load_settings().exchange.testnet)
    try:
        ticker = await exchange.ticker(symbol)
    finally:
        await exchange.disconnect()
    price = ticker.get("last") or ticker.get("close")
    if price is None:
        raise ValueError(f"no ticker price available for {symbol}")
    return Decimal(str(price))


@app.command("decisions")
def trade_decisions(
    symbol: str = typer.Option(..., "--symbol"),
    limit: int = typer.Option(20, "--limit"),
    json_output: bool = typer.Option(False, "--json"),
    output_format: str = output_format_option(),
) -> None:
    """Show recent System 1 decisions."""
    database = build_database()
    with database.session() as session:
        records = DecisionRepository(session).list_decisions(symbol=symbol, limit=limit)
    decisions = [
        {
            "id": row.id,
            "timestamp": row.timestamp.isoformat(),
            "symbol": row.symbol,
            "timeframe": row.timeframe,
            "decision_type": row.decision_type,
            "action": row.action,
            "confidence": str(row.confidence),
            "expected_return": str(row.expected_return),
            "trade_id": row.trade_id,
            "trading_mode": row.trading_mode,
        }
        for row in records
    ]
    if json_output:
        output_format = "json"
    emit(
        {"decisions": decisions},
        "decisions",
        output_format,
        columns=DECISION_COLUMNS,
        summary=f"{len(decisions)} decisions",
    )


@app.command("open")
def trade_open(
    symbol: str = typer.Option(..., "--symbol"),
    side: str = typer.Option(..., "--side"),
    stake: float = typer.Option(..., "--stake"),
    leverage: float = typer.Option(1.0, "--leverage"),
    timeframe: str = typer.Option("15m", "--timeframe"),
) -> None:
    """Manually open a paper position at the live ticker price."""
    side = side.strip().lower()
    if side not in {"long", "short"}:
        typer.echo(json.dumps({"status": "error", "error": "side must be long or short"}))
        raise typer.Exit(code=2)
    if stake <= 0 or leverage < 1:
        typer.echo(json.dumps({"status": "error", "error": "stake must be > 0 and leverage >= 1"}))
        raise typer.Exit(code=2)
    settings = load_settings()
    try:
        price = _run_async(_last_price(symbol))
    except Exception as exc:
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))
        raise typer.Exit(code=1)
    stake_d = Decimal(str(stake))
    leverage_d = Decimal(str(leverage))
    quantity = stake_d * leverage_d / price
    fee = price * quantity * Decimal(str(settings.paper.taker_fee))
    trade_id = str(uuid.uuid4())
    database = build_database()
    database.create_all()
    with database.session() as session:
        trades = TradeRepository(session)
        trade = trades.create(
            trade_id=trade_id,
            exchange=settings.exchange.name,
            symbol=symbol,
            side=side,
            entry_price=price,
            quantity=quantity,
            stake_amount=stake_d,
            leverage=leverage_d,
            timeframe=timeframe,
            trading_mode="paper",
        )
        trade.fees = fee
        trades.record_event(
            trade_id,
            "opened",
            {"source": "manual", "entry_price": str(price)},
        )
        orders = OrderRepository(session)
        order = orders.create(
            exchange=settings.exchange.name,
            symbol=symbol,
            side="buy" if side == "long" else "sell",
            order_type="market",
            amount=quantity,
            price=price,
            trade_id=trade_id,
            trading_mode="paper",
            status="ACKNOWLEDGED",
        )
        orders.apply_exchange_state(
            order,
            status="FILLED",
            filled=quantity,
            average_price=price,
            exchange_order_id=f"manual-{uuid.uuid4().hex}",
        )
        orders.record_event(order, event_type="filled", payload={"manual": True})
    typer.echo(
        json.dumps(
            {
                "status": "opened",
                "trade_id": trade_id,
                "symbol": symbol,
                "side": side,
                "entry_price": str(price),
                "quantity": str(quantity),
                "stake": str(stake_d),
                "leverage": str(leverage_d),
                "fee": str(fee),
            },
            indent=2,
        )
    )


@app.command("close")
def trade_close(
    symbol: str = typer.Option(..., "--symbol"),
    portion: float = typer.Option(1.0, "--portion"),
) -> None:
    """Close all or part of an open paper position at the live ticker price."""
    if not 0 < portion <= 1:
        typer.echo(json.dumps({"status": "error", "error": "portion must be in (0, 1]"}))
        raise typer.Exit(code=2)
    database = build_database()
    database.create_all()
    with database.session() as session:
        open_trades = TradeRepository(session).get_open(symbol)
    if not open_trades:
        typer.echo(json.dumps({"status": "error", "error": f"no open position for {symbol}"}))
        raise typer.Exit(code=1)
    trade = open_trades[0]
    trade_id = trade.id
    trade_side = trade.side
    trade_entry = trade.entry_price
    trade_qty = trade.quantity
    trade_fees = trade.fees or Decimal("0")
    settings = load_settings()
    try:
        price = _run_async(_last_price(symbol))
    except Exception as exc:
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))
        raise typer.Exit(code=1)
    fraction = Decimal(str(portion))
    close_qty = trade_qty * fraction
    direction = Decimal("1") if trade_side == "long" else Decimal("-1")
    close_fee = price * close_qty * Decimal(str(settings.paper.taker_fee))
    gross = (price - trade_entry) * close_qty * direction
    open_fee_share = trade_fees * fraction
    net = gross - open_fee_share - close_fee
    full_close = fraction >= Decimal("1")
    with database.session() as session:
        trades = TradeRepository(session)
        orders = OrderRepository(session)
        order = orders.create(
            exchange=settings.exchange.name,
            symbol=symbol,
            side="sell" if trade_side == "long" else "buy",
            order_type="market",
            amount=close_qty,
            price=price,
            trade_id=trade_id,
            reduce_only=True,
            trading_mode="paper",
            status="ACKNOWLEDGED",
        )
        orders.apply_exchange_state(
            order,
            status="FILLED",
            filled=close_qty,
            average_price=price,
            exchange_order_id=f"manual-{uuid.uuid4().hex}",
        )
        orders.record_event(order, event_type="filled", payload={"manual": True, "reduce_only": True})
        if full_close:
            trades.close(
                trade_id,
                exit_price=price,
                realized_profit=net,
                fees=close_fee,
                exit_reason="manual",
            )
        else:
            db_trade = trades.get(trade_id)
            if db_trade is None:
                raise ValueError(f"trade {trade_id} disappeared")
            db_trade.quantity = db_trade.quantity - close_qty
            db_trade.realized_profit = (db_trade.realized_profit or Decimal("0")) + net
            db_trade.fees = (db_trade.fees or Decimal("0")) - open_fee_share + close_fee
            trades.record_event(
                trade_id,
                "reduced",
                {"quantity": str(close_qty), "exit_price": str(price), "realized_profit": str(net)},
            )
    typer.echo(
        json.dumps(
            {
                "status": "closed" if full_close else "reduced",
                "trade_id": trade_id,
                "symbol": symbol,
                "exit_price": str(price),
                "quantity": str(close_qty),
                "realized_profit": str(net),
                "portion": float(fraction),
            },
            indent=2,
        )
    )


@app.command("status")
def trade_status(
    output_format: str = output_format_option(),
) -> None:
    """Show trading status."""
    service = TradingService()
    status = service.status()
    render(status, output_format, title="Trading Status")


@app.command("list")
def trade_list(
    open_only: bool = typer.Option(False, "--open"),
    output_format: str = output_format_option(),
) -> None:
    """List trades."""
    database = build_database()
    with database.session() as session:
        records = TradeRepository(session).list_trades(open_only=open_only)
    trades = [
        {
            "id": row.id,
            "exchange": row.exchange,
            "symbol": row.symbol,
            "side": row.side,
            "is_open": row.is_open,
            "timeframe": row.timeframe,
            "entry_price": str(row.entry_price),
            "exit_price": str(row.exit_price) if row.exit_price is not None else None,
            "quantity": str(row.quantity),
            "stake_amount": str(row.stake_amount),
            "leverage": str(row.leverage),
            "stop_loss": str(row.stop_loss) if row.stop_loss is not None else None,
            "take_profit": str(row.take_profit) if row.take_profit is not None else None,
            "unrealized_profit": str(row.unrealized_profit),
            "realized_profit": str(row.realized_profit),
            "fees": str(row.fees),
            "open_date": row.open_date.isoformat(),
            "close_date": row.close_date.isoformat() if row.close_date else None,
            "exit_reason": row.exit_reason,
            "trading_mode": row.trading_mode,
        }
        for row in records
    ]
    emit(
        {"trades": trades, "count": len(trades)},
        "trades",
        output_format,
        columns=TRADE_LIST_COLUMNS,
        summary=_trade_summary(trades),
    )


@app.command("start")
def trade_start(
    mode: str = typer.Option("paper", "--mode"),
    symbols: str = typer.Option(
        "", "--symbols", help="Comma-separated override; defaults to trading.symbols in config."
    ),
    timeframes: str = typer.Option(
        "", "--timeframes", help="Comma-separated override; defaults to trading.default_timeframe."
    ),
    stake: float | None = typer.Option(
        None, "--stake", help="Base stake per trade; defaults to trading.default_stake."
    ),
    leverage: float = typer.Option(1.0, "--leverage"),
    poll_interval: float = typer.Option(5.0, "--poll-interval", help="Seconds between candle polls."),
    report_interval: float = typer.Option(30.0, "--report-interval", help="Seconds between periodic position/signal summaries."),
    confirm_live: bool = typer.Option(False, "--confirm-live"),
    confirm_phrase: str = typer.Option("", "--confirm-phrase"),
) -> None:
    """Start the trading loop in the foreground until interrupted."""
    async def _start() -> None:
        service = TradingService()
        settings = load_settings()
        symbols_list = [s.strip() for s in symbols.split(",") if s.strip()]
        if not symbols_list:
            symbols_list = list(settings.trading.symbols)
        timeframes_list = [t.strip() for t in timeframes.split(",") if t.strip()]
        if not timeframes_list:
            timeframes_list = [settings.trading.default_timeframe]
        base_stake = _resolve_base_stake(stake, settings)
        try:
            model = ModelService().load_active()
        except ModelUnavailable as exc:
            typer.echo(json.dumps({"status": "rejected", "error": str(exc)}, indent=2))
            return

        exchange = ExchangeService()
        await exchange.connect(testnet=settings.exchange.testnet)
        result = service.start(
            model=model,
            adapter=exchange.adapter,
            symbols=symbols_list,
            timeframes=timeframes_list,
            stake=Decimal(str(base_stake)),
            leverage=leverage,
            mode=mode,
            confirm_live=confirm_live,
            confirm_phrase=confirm_phrase,
            poll_interval_seconds=poll_interval,
            report_interval_seconds=report_interval,
        )
        print(json.dumps(result, indent=2), flush=True)
        if result.get("status") != "started":
            await exchange.disconnect()
            return
        print(
            json.dumps(
                {
                    "status": "running",
                    "message": "paper engine active; press Ctrl-C or send SIGINT to stop",
                }
            ),
            flush=True,
        )
        try:
            await service.run()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            if service._loop is not None:
                await service._loop.stop()
            await exchange.disconnect()
        print(json.dumps(service.status(), indent=2), flush=True)

    _run_async(_start())


@app.command("stop")
def trade_stop() -> None:
    """Stop trading loop."""
    service = TradingService()
    result = service.stop()
    typer.echo(json.dumps(result, indent=2))