"""Exchange CLI commands (Sprint 3)."""
from __future__ import annotations

import asyncio
import json

import typer

from system1.services import ExchangeService

app = typer.Typer(help="Exchange operations.")


def _run_async(coro):
    return asyncio.run(coro)


def _with_service(coro_func):
    """Decorator that ensures ExchangeService is connected and always disconnects."""
    async def wrapper(*args, **kwargs):
        service = ExchangeService()
        await service._ensure_connected()
        try:
            return await coro_func(service, *args, **kwargs)
        finally:
            await service.disconnect()
    return _run_async(wrapper())


@app.command("connect")
def exchange_connect(
    testnet: bool | None = typer.Option(
        None, "--testnet/--mainnet", help="Use testnet or mainnet (default: config)"
    ),
) -> None:
    """Connect to the exchange."""
    async def _connect():
        from system1.core.settings import load_settings

        settings = load_settings()
        resolved = settings.exchange.testnet if testnet is None else testnet
        service = ExchangeService()
        await service.connect(testnet=resolved)
        try:
            status = await service.status()
        finally:
            await service.disconnect()
        typer.echo(
            json.dumps(
                {
                    "connected": status.get("connected", False),
                    "exchange": settings.exchange.name,
                    "testnet": resolved,
                },
                indent=2,
            )
        )
    _run_async(_connect())


@app.command("status")
def exchange_status() -> None:
    """Show exchange connection status."""
    async def _status(service: ExchangeService):
        status = await service.status()
        typer.echo(json.dumps(status, indent=2))
    _with_service(_status)


@app.command("balance")
def exchange_balance() -> None:
    """Show account balance."""
    async def _balance(service: ExchangeService):
        balance = await service.balance()
        typer.echo(json.dumps(balance, indent=2))
    _with_service(_balance)


@app.command("markets")
def exchange_markets(
    symbol: str | None = typer.Option(None, "--symbol", help="Filter by symbol"),
) -> None:
    """List markets."""
    async def _markets(service: ExchangeService):
        markets = await service.markets(symbol=symbol)
        typer.echo(json.dumps(markets, indent=2))
    _with_service(_markets)


@app.command("positions")
def exchange_positions() -> None:
    """Show open positions."""
    async def _positions(service: ExchangeService):
        positions = await service.positions()
        typer.echo(json.dumps(positions, indent=2))
    _with_service(_positions)


@app.command("ticker")
def exchange_ticker(
    symbol: str = typer.Option(..., "--symbol", help="Trading symbol"),
) -> None:
    """Show ticker for symbol."""
    async def _ticker(service: ExchangeService):
        ticker = await service.ticker(symbol)
        typer.echo(json.dumps(ticker, indent=2))
    _with_service(_ticker)


@app.command("reconcile")
def exchange_reconcile(
    symbol: str | None = typer.Option(None, "--symbol", help="Filter by symbol"),
) -> None:
    """Reconcile local state with exchange."""
    async def _reconcile(service: ExchangeService):
        from system1.persistence.database import build_database
        from system1.persistence.repositories.order_repository import OrderRepository
        from system1.persistence.repositories.trade_repository import TradeRepository
        
        # Get local open orders and trades
        database = build_database()
        with database.session() as session:
            open_orders = OrderRepository(session).open_orders(symbol=symbol)
            open_trades = TradeRepository(session).get_open(symbol=symbol)
        
        report = await service.reconcile(
            local_open_orders=open_orders,
            local_open_trades=open_trades,
            symbol=symbol,
        )
        typer.echo(json.dumps(report, indent=2))
    _with_service(_reconcile)