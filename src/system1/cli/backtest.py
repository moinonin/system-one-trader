"""Backtest CLI commands (Sprint 11)."""
from __future__ import annotations

import json
from decimal import Decimal

import typer

from system1.models import ModelUnavailable
from system1.services import BacktestService, ModelService

app = typer.Typer(help="Backtesting operations.")


def _load_model(spec: str | None = None):
    service = ModelService()
    try:
        if spec:
            name, _, version = spec.partition(":")
            record = service.registry._record(name, version or "1.0.0")
            from system1.models import TraderS1Adapter

            return TraderS1Adapter(record.artifact_path).load()
        return service.load_active()
    except (ModelUnavailable, KeyError, OSError, ValueError) as exc:
        typer.echo(json.dumps({"status": "rejected", "error": str(exc)}, indent=2))
        raise typer.Exit(code=2)


@app.command("run")
def backtest_run(
    model: str = typer.Option(None, "--model"),
    symbol: str = typer.Option(..., "--symbol"),
    timeframe: str = typer.Option(..., "--timeframe"),
    start: str = typer.Option(..., "--start"),
    end: str = typer.Option(..., "--end"),
    stake: float = typer.Option(100.0, "--stake"),
    leverage: float = typer.Option(1.0, "--leverage"),
) -> None:
    """Run a backtest."""
    loaded = _load_model(model)
    service = BacktestService()
    result = service.run(
        model=loaded,
        symbol=symbol,
        timeframe=timeframe,
        start=start,
        end=end,
        stake=Decimal(str(stake)),
        leverage=Decimal(str(leverage)),
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("matrix")
def backtest_matrix(
    model: str = typer.Option(None, "--model"),
    symbol: str = typer.Option(..., "--symbol"),
    timeframes: str = typer.Option(..., "--timeframes"),
    start: str = typer.Option(..., "--start"),
    end: str = typer.Option(..., "--end"),
    stake: float = typer.Option(100.0, "--stake"),
    leverage: float = typer.Option(1.0, "--leverage"),
) -> None:
    """Run backtest matrix across timeframes."""
    loaded = _load_model(model)
    service = BacktestService()
    result = service.matrix(
        model=loaded,
        symbol=symbol,
        timeframes=[t.strip() for t in timeframes.split(",") if t.strip()],
        start=start,
        end=end,
        stake=Decimal(str(stake)),
        leverage=Decimal(str(leverage)),
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("list")
def backtest_list(
    limit: int = typer.Option(20, "--limit"),
) -> None:
    """List persisted backtest runs."""
    service = BacktestService()
    typer.echo(json.dumps({"runs": service.list_runs(limit=limit)}, indent=2))


@app.command("compare")
def backtest_compare(
    run_a: str = typer.Option(..., "--run-id", "--run-a"),
    run_b: str = typer.Option(..., "--run-b"),
) -> None:
    """Compare two backtest runs."""
    service = BacktestService()
    result = service.compare(run_a, run_b)
    typer.echo(json.dumps(result, indent=2))


@app.command("report")
def backtest_report(
    run_id: str = typer.Option(..., "--run-id"),
    format: str = typer.Option("markdown", "--format"),
) -> None:
    """Generate backtest report."""
    service = BacktestService()
    result = service.report(run_id, format)
    typer.echo(json.dumps(result, indent=2))
