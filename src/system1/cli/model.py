"""Model CLI commands (Sprints 6-7)."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import typer

from system1.core.exceptions import ModelError
from system1.core.settings import load_settings
from system1.market_data.downloader import parse_timestamp
from system1.models import System1Model
from system1.models.inference import InferenceEngine
from system1.models.training import train_market_model
from system1.services import DataService, ModelService

app = typer.Typer(help="Model management.")


def _run_async(coro):
    return asyncio.run(coro)


async def _load_candles(
    symbol: str,
    timeframe: str,
    *,
    start: str | None = None,
    end: str | None = None,
    limit: int = 1000,
) -> list[list[float]]:
    settings = load_settings()
    exchange = settings.exchange.name
    service = DataService()
    rows = service.service.query(
        exchange=exchange,
        symbol=symbol,
        timeframe=timeframe,
        start=parse_timestamp(start),
        end=parse_timestamp(end, end=True),
        limit=limit,
    )
    if rows:
        return rows
    # Nothing stored yet: fetch a live window so evaluate/train still work.
    from system1.exchange import build_ccxt_client

    client = await build_ccxt_client(
        exchange_name=exchange, testnet=settings.exchange.testnet
    )
    await client.connect()
    try:
        return await client.fetch_ohlcv(symbol, timeframe, limit=limit)
    finally:
        await client.disconnect()


def _resolve_model(spec: str | None) -> tuple[System1Model, str, str]:
    service = ModelService()
    if spec:
        name, _, version = spec.partition(":")
        record = service.registry._record(name, version or "1.0.0")
        from system1.models import TraderS1Adapter

        return TraderS1Adapter(record.artifact_path).load(), name, record.version
    record = service.registry.active_record()
    if record is None:
        typer.echo(
            json.dumps(
                {"status": "rejected", "error": "no active model; pass --model name:version"},
                indent=2,
            )
        )
        raise typer.Exit(code=2)
    from system1.models import TraderS1Adapter

    return TraderS1Adapter(record.artifact_path).load(), record.name, record.version


@app.command("list")
def model_list() -> None:
    """List registered models."""
    service = ModelService()
    models = service.list()
    typer.echo(json.dumps(models, indent=2))


@app.command("inspect")
def model_inspect(
    name: str = typer.Option(..., "--model", help="Model name"),
    version: str = typer.Option(..., "--version", help="Model version"),
) -> None:
    """Inspect a model."""
    service = ModelService()
    info = service.inspect(name, version)
    typer.echo(json.dumps(info, indent=2))


@app.command("evaluate")
def model_evaluate(
    model: str = typer.Option(None, "--model", help="Model name:version (default: active)"),
    symbol: str = typer.Option(..., "--symbol"),
    timeframe: str = typer.Option("15m", "--timeframe"),
    offline: bool = typer.Option(False, "--offline", help="Evaluate over stored candles."),
    start: str | None = typer.Option(None, "--start"),
    end: str | None = typer.Option(None, "--end"),
) -> None:
    """Evaluate a model on current or stored market data."""
    loaded, name, version = _resolve_model(model)
    if offline:
        try:
            candles = _run_async(
                _load_candles(symbol, timeframe, start=start, end=end, limit=1000)
            )
        except Exception as exc:
            typer.echo(json.dumps({"status": "error", "error": str(exc)}))
            raise typer.Exit(code=1)
        typer.echo(
            json.dumps(
                _offline_evaluate(loaded, name, version, symbol, timeframe, candles),
                indent=2,
            )
        )
        return
    try:
        candles = _run_async(_load_candles(symbol, timeframe, limit=500))
    except Exception as exc:
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))
        raise typer.Exit(code=1)
    if len(candles) < 30:
        typer.echo(
            json.dumps(
                {"status": "error", "error": f"need at least 30 candles, got {len(candles)}"}
            )
        )
        raise typer.Exit(code=1)
    engine = InferenceEngine(loaded, timeout_ms=5000)
    decision = engine.evaluate_entry(
        symbol=symbol,
        timeframe=timeframe,
        ohlcv=candles,
        context={"timeframe_mins": _timeframe_minutes(timeframe)},
        base_stake=float(load_settings().trading.default_stake),
        default_leverage=float(load_settings().trading.default_leverage),
    )
    typer.echo(
        json.dumps(
            {
                "model": {"name": name, "version": version},
                "symbol": symbol,
                "timeframe": timeframe,
                "candles": len(candles),
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "decision": decision.to_dict(),
            },
            indent=2,
        )
    )


def _timeframe_minutes(timeframe: str) -> float:
    from system1.market_data.timeframes import timeframe_to_ms

    return timeframe_to_ms(timeframe) / 60_000.0


def _offline_evaluate(
    model: System1Model,
    name: str,
    version: str,
    symbol: str,
    timeframe: str,
    candles: list[list[float]],
    *,
    horizon_bars: int = 4,
    fee: float = 0.0012,
) -> dict:
    """Walk-forward evaluation on stored candles (no future leakage)."""
    minimum = 30
    if len(candles) < minimum + horizon_bars:
        return {
            "status": "error",
            "error": f"need at least {minimum + horizon_bars} candles, got {len(candles)}",
        }
    settings = load_settings()
    engine = InferenceEngine(model, timeout_ms=5000)
    taken = wins = directional = samples = timeouts = 0
    for i in range(minimum, len(candles) - horizon_bars):
        window = candles[max(0, i - 119) : i + 1]
        try:
            decision = engine.evaluate_entry(
                symbol=symbol,
                timeframe=timeframe,
                ohlcv=window,
                context={"timeframe_mins": _timeframe_minutes(timeframe)},
                base_stake=float(settings.trading.default_stake),
                default_leverage=float(settings.trading.default_leverage),
            )
        except ModelError:
            timeouts += 1
            continue
        if decision.action == "DO_NOTHING":
            continue
        close = candles[i][4]
        forward = candles[i + horizon_bars][4] / close - 1.0 if close else 0.0
        samples += 1
        taken += 1
        if (decision.action == "GO_LONG" and forward > 0) or (
            decision.action == "GO_SHORT" and forward < 0
        ):
            directional += 1
        if (decision.action == "GO_LONG" and forward > fee) or (
            decision.action == "GO_SHORT" and forward < -fee
        ):
            wins += 1
    return {
        "model": {"name": name, "version": version},
        "symbol": symbol,
        "timeframe": timeframe,
        "offline": True,
        "bars_evaluated": len(candles),
        "signals": samples,
        "timeouts": timeouts,
        "directional_accuracy": directional / taken if taken else 0.0,
        "win_rate": wins / taken if taken else 0.0,
        "take_rate": taken / (len(candles) - horizon_bars - minimum)
        if len(candles) > horizon_bars + minimum
        else 0.0,
    }


@app.command("train")
def model_train(
    dataset: str = typer.Option("market-level", "--dataset"),
    timeframe: str = typer.Option("15m", "--timeframe"),
    symbol: str = typer.Option("BTC/USDT:USDT", "--symbol"),
    start: str | None = typer.Option(None, "--start"),
    end: str | None = typer.Option(None, "--end"),
    output_dir: str | None = typer.Option(None, "--output-dir"),
    horizon_bars: int = typer.Option(4, "--horizon-bars"),
) -> None:
    """Train a new market-level model and register the artifact."""
    if dataset != "market-level":
        typer.echo(
            json.dumps(
                {"status": "rejected", "error": "only --dataset market-level is supported"}
            )
        )
        raise typer.Exit(code=2)

    async def _train() -> None:
        settings = load_settings()
        service = DataService()
        rows = service.service.query(
            exchange=settings.exchange.name,
            symbol=symbol,
            timeframe=timeframe,
            start=parse_timestamp(start),
            end=parse_timestamp(end, end=True),
        )
        if not rows:
            typer.echo(json.dumps({"status": "downloading market data"}, indent=2))
            await service.download(
                exchange=settings.exchange.name,
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
            )
            rows = service.service.query(
                exchange=settings.exchange.name,
                symbol=symbol,
                timeframe=timeframe,
                start=parse_timestamp(start),
                end=parse_timestamp(end, end=True),
            )
        if not rows:
            typer.echo(json.dumps({"status": "error", "error": "no candles available"}))
            raise typer.Exit(code=1)
        result = train_market_model(
            rows,
            timeframe=timeframe,
            horizon_bars=horizon_bars,
            output_dir=output_dir,
            model_name=symbol.split("/")[0].lower(),
            progress=lambda msg: typer.echo(json.dumps({"progress": msg}), err=True),
        )
        ModelService().registry.sync()
        typer.echo(json.dumps(result.as_dict(), indent=2))

    _run_async(_train())


@app.command("activate")
def model_activate(
    model: str = typer.Option(..., "--model"),
    version: str = typer.Option(..., "--version"),
) -> None:
    """Activate a model for live trading."""
    service = ModelService()
    result = service.activate(model, version)
    typer.echo(json.dumps(result, indent=2))


@app.command("deactivate")
def model_deactivate(
    model: str = typer.Option(..., "--model"),
    version: str = typer.Option(..., "--version"),
) -> None:
    """Deactivate a model."""
    service = ModelService()
    result = service.deactivate(model, version)
    typer.echo(json.dumps(result, indent=2))


@app.command("rollback")
def model_rollback(
    model: str = typer.Option(..., "--model"),
    version: str = typer.Option(..., "--version"),
) -> None:
    """Rollback a model activation."""
    service = ModelService()
    result = service.rollback(model, version)
    typer.echo(json.dumps(result, indent=2))
