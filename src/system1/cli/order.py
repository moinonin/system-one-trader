"""Order CLI commands (Sprint 9)."""
from __future__ import annotations

import asyncio
import json

import typer

from system1.services import ExecutionService

app = typer.Typer(help="Order operations.")


@app.command("submit")
def order_submit(
    symbol: str = typer.Option(..., "--symbol"),
    side: str = typer.Option(..., "--side"),
    type: str = typer.Option("market", "--type"),
    amount: float = typer.Option(..., "--amount"),
    price: float | None = typer.Option(None, "--price"),
    mark_price: float | None = typer.Option(
        None, "--mark-price", help="Reference price override (defaults to live ticker)."
    ),
    reduce_only: bool = typer.Option(False, "--reduce-only"),
) -> None:
    """Submit an order."""
    async def _submit() -> None:
        service = ExecutionService()
        order = await service.submit(
            symbol=symbol,
            side=side,
            order_type=type,
            amount=amount,
            price=price,
            mark_price=mark_price,
            reduce_only=reduce_only,
        )
        typer.echo(json.dumps(order, indent=2))

    asyncio.run(_submit())


@app.command("cancel")
def order_cancel(
    order_id: str = typer.Option(..., "--order-id"),
) -> None:
    """Cancel an order."""
    async def _cancel() -> None:
        service = ExecutionService()
        result = await service.cancel(order_id)
        typer.echo(json.dumps({"cancelled": result}, indent=2))

    asyncio.run(_cancel())


@app.command("status")
def order_status(
    order_id: str = typer.Option(..., "--order-id"),
) -> None:
    """Show order status."""
    service = ExecutionService()
    status = service.status(order_id=order_id)
    typer.echo(json.dumps(status, indent=2))


@app.command("list")
def order_list(
    status: str | None = typer.Option(None, "--status"),
    symbol: str | None = typer.Option(None, "--symbol"),
) -> None:
    """List orders."""
    service = ExecutionService()
    typer.echo(json.dumps(service.list(symbol=symbol, status=status), indent=2))