"""Backtest CLI commands (Sprints 11, 20)."""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import typer

from system1.cli.output import emit, output_format_option
from system1.models import ModelUnavailable
from system1.services import BacktestService, ModelService

app = typer.Typer(help="Backtesting operations.")


def _detect_ledger_adapter(path: Path):
    """Pick the ledger adapter by schema fingerprint (Sprint 20)."""
    import sqlite3

    from system1.backtesting.ledgers import FreqtradeLedgerAdapter, System1LedgerAdapter

    con = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(trades)")}
    finally:
        con.close()
    if {"pair", "close_profit_abs"} <= columns:
        return FreqtradeLedgerAdapter(path)
    if {"symbol", "realized_profit", "fees"} <= columns:
        return System1LedgerAdapter(path)
    raise ValueError(
        f"unsupported ledger format: {path.name} (expected system1 or Freqtrade trades table)"
    )


@app.command("reconcile")
def backtest_reconcile(
    ledger: str = typer.Option(
        ..., "--ledger", help="Ledger sqlite path (system1 or Freqtrade format)."
    ),
    tolerance: float = typer.Option(0.01, "--tolerance", help="Max |delta| per trade in USDT."),
    output_format: str = output_format_option(),
) -> None:
    """Tier A: replay recorded fills and reconcile net PnL to the cent."""
    from system1.backtesting.replay import ReplayEngine

    path = Path(ledger)
    if not path.is_file():
        typer.echo(json.dumps({"status": "error", "error": f"ledger not found: {ledger}"}))
        raise typer.Exit(code=2)
    try:
        adapter = _detect_ledger_adapter(path)
    except ValueError as exc:
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))
        raise typer.Exit(code=2)

    report = ReplayEngine(tolerance=Decimal(str(tolerance))).replay_ledger(adapter)
    payload = {
        "ledger": report.ledger,
        "adapter": report.adapter,
        "tolerance": str(report.tolerance),
        "passed": report.passed,
        "trade_count": report.trade_count,
        "recorded_total": str(report.recorded_total),
        "replayed_total": str(report.replayed_total),
        "delta_total": str(report.delta_total),
        "max_abs_delta": str(report.max_abs_delta),
        "mean_abs_delta": str(report.mean_abs_delta),
        "cost_model": {
            key: (str(value) if isinstance(value, Decimal) else value)
            for key, value in report.cost_model.items()
        },
        "rows": [
            {
                "symbol": row["symbol"],
                "side": row["side"],
                "recorded_net": str(row["recorded_net"]),
                "replayed_net": str(row["replayed_net"]),
                "delta": str(row["delta"]),
                "recorded_fees": str(row["recorded_fees"]),
                "fee_bps": str(row["fee_bps"]),
                "funding_fees": str(row["funding_fees"]),
                "exit_reason": row["exit_reason"],
                "passed": row["passed"],
            }
            for row in report.rows
        ],
    }
    emit(
        payload,
        "rows",
        output_format,
        columns=[
            "symbol", "side", "recorded_net", "replayed_net", "delta",
            "recorded_fees", "fee_bps", "exit_reason",
        ],
        summary=report.summary_line(),
        empty_message="No closed trades in ledger.",
    )
    if not report.passed:
        raise typer.Exit(code=1)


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


@app.command("forecast")
def backtest_forecast(
    model: str = typer.Option(None, "--model"),
    symbols: str = typer.Option(
        ..., "--symbols", help="Comma-separated symbol list for the portfolio replay."
    ),
    timeframe: str = typer.Option(..., "--timeframe"),
    start: str = typer.Option(..., "--start"),
    end: str = typer.Option(..., "--end"),
    stake: float = typer.Option(100.0, "--stake"),
    leverage: float = typer.Option(1.0, "--leverage"),
    funding_rate: float = typer.Option(
        0.0, "--funding-rate", help="Per-bar funding rate on open notional (default 0)."
    ),
    bootstrap: int = typer.Option(1000, "--bootstrap", help="Bootstrap resamples for the CI."),
    report: str | None = typer.Option(None, "--report", help="Write a markdown report here."),
    output_format: str = output_format_option(),
) -> None:
    """Tier B: multi-symbol in-sample forecast with bootstrap CI (Sprint 20)."""
    loaded = _load_model(model)
    service = BacktestService()
    result = service.forecast(
        model=loaded,
        symbols=[s.strip() for s in symbols.split(",") if s.strip()],
        timeframe=timeframe,
        start=start,
        end=end,
        stake=Decimal(str(stake)),
        leverage=Decimal(str(leverage)),
        funding_rate=Decimal(str(funding_rate)),
        bootstrap=bootstrap,
        report_path=report,
    )
    summary = (
        f"Forecast | Trades {result['metrics']['total_trades']} | "
        f"Net {result['forecast']['net_profit']} | "
        f"90% CI [{result['forecast']['ci_low']:,.4f}, {result['forecast']['ci_high']:,.4f}]"
    )
    emit(
        result,
        "trades",
        output_format,
        columns=["symbol", "side", "net_pnl", "exit_price", "exit_reason"],
        summary=f"{summary} | {result['caveat']}",
        empty_message="No trades in the replay window.",
    )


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
