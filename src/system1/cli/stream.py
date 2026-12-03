"""Stream CLI commands (Sprint 4)."""
from __future__ import annotations

import asyncio
import json
import time

import typer

from system1.core.events import EventBus
from system1.exchange.websocket import BybitWebSocketClient
from system1.core.settings import load_settings
from system1.persistence.database import build_database
from system1.persistence.repositories.config_repository import ConfigRepository

app = typer.Typer(help="WebSocket streaming.")

STREAM_KEY = "stream.status"


def _persist(status: dict) -> None:
    database = build_database()
    database.create_all()
    with database.session() as session:
        ConfigRepository(session).set(STREAM_KEY, status)


@app.command("run")
def stream_run(
    symbols: str = typer.Option(..., "--symbols", help="Comma-separated symbols"),
    timeframes: str = typer.Option("15m", "--timeframes", help="Comma-separated timeframes"),
    duration: int | None = typer.Option(None, "--duration", help="Run duration in seconds"),
) -> None:
    """Run WebSocket stream."""
    settings = load_settings()
    symbols_list = [s.strip() for s in symbols.split(",") if s.strip()]
    timeframes_list = [t.strip() for t in timeframes.split(",") if t.strip()]

    bus = EventBus()
    client = BybitWebSocketClient(
        symbols=symbols_list,
        timeframes=timeframes_list,
        bus=bus,
        testnet=settings.exchange.testnet,
        api_key=settings.exchange.api_key.get_secret_value() if settings.exchange.api_key else None,
        api_secret=settings.exchange.api_secret.get_secret_value() if settings.exchange.api_secret else None,
    )

    async def run() -> None:
        queue = bus.subscribe("candle_closed", lane=None)
        consumed = {"events": 0}

        async def consume() -> None:
            while True:
                await queue.get()
                consumed["events"] += 1

        consumer = asyncio.create_task(consume())
        try:
            await client.run(duration_s=duration)
        finally:
            consumer.cancel()
            try:
                await consumer
            except asyncio.CancelledError:
                pass
            status = client.status()
            status["consumed_events"] = consumed["events"]
            status["finished_at"] = time.time()
            _persist(status)

    asyncio.run(run())
    typer.echo(json.dumps(client.status(), indent=2))


@app.command("status")
def stream_status() -> None:
    """Show stream status."""
    database = build_database()
    database.create_all()
    with database.session() as session:
        status = ConfigRepository(session).get(STREAM_KEY)
    if not status:
        typer.echo(json.dumps({"status": "no active stream"}, indent=2))
        return
    last_message = status.get("last_message_at")
    age = time.time() - last_message if last_message else None
    status["seconds_since_last_message"] = round(age, 1) if age is not None else None
    status["active"] = bool(
        status.get("connected") and age is not None and age <= 30.0
    )
    typer.echo(json.dumps(status, indent=2))
