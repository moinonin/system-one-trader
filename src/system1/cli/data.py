"""Data CLI commands (Sprint 5)."""
from __future__ import annotations

import asyncio
import json

import typer

from system1.services import DataService
from system1.core.settings import load_settings

app = typer.Typer(help="Market data operations.")


def _run_async(coro):
    return asyncio.run(coro)


@app.command("download")
def data_download(
    exchange: str = typer.Option("bybit", "--exchange"),
    symbol: str = typer.Option(..., "--symbol"),
    timeframe: str = typer.Option(..., "--timeframe"),
    start: str | None = typer.Option(None, "--start"),
    end: str | None = typer.Option(None, "--end"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Download historical OHLCV data."""
    async def _download():
        service = DataService()
        meta = await service.download(
            exchange=exchange, symbol=symbol, timeframe=timeframe, start=start, end=end
        )
        typer.echo(json.dumps(meta, indent=2))
    _run_async(_download())


@app.command("update")
def data_update(
    symbol: str = typer.Option(..., "--symbol"),
    timeframe: str = typer.Option(..., "--timeframe"),
) -> None:
    """Update existing data to now."""
    async def _update():
        service = DataService()
        exchange = load_settings().exchange.name
        meta = await service.update(
            exchange=exchange, symbol=symbol, timeframe=timeframe
        )
        typer.echo(json.dumps(meta, indent=2))
    _run_async(_update())


@app.command("status")
def data_status(
    symbol: str | None = typer.Option(None, "--symbol"),
    timeframe: str | None = typer.Option(None, "--timeframe"),
) -> None:
    """Show data status."""
    service = DataService()
    status = service.status(symbol=symbol, timeframe=timeframe)
    typer.echo(json.dumps(status, indent=2))


@app.command("inspect")
def data_inspect(
    exchange: str = typer.Option("bybit", "--exchange"),
    symbol: str = typer.Option(..., "--symbol"),
    timeframe: str = typer.Option(..., "--timeframe"),
    limit: int = typer.Option(20, "--limit"),
) -> None:
    """Inspect stored candles."""
    service = DataService()
    inspection = service.inspect(exchange=exchange, symbol=symbol, timeframe=timeframe)
    typer.echo(json.dumps(inspection, indent=2))


@app.command("validate")
def data_validate(
    exchange: str = typer.Option("bybit", "--exchange"),
    symbol: str = typer.Option(..., "--symbol"),
    timeframe: str = typer.Option(..., "--timeframe"),
    strict: bool = typer.Option(False, "--strict"),
) -> None:
    """Validate OHLCV integrity."""
    service = DataService()
    report = service.validate(exchange=exchange, symbol=symbol, timeframe=timeframe, strict=strict)
    typer.echo(json.dumps(report, indent=2))