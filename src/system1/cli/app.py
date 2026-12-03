"""Root Typer application for the ``s1`` CLI."""
from __future__ import annotations

import json
import os

import typer

from system1 import __version__
from system1.cli import (
    backtest as backtest_cli,
    config as config_cli,
    data as data_cli,
    db as db_cli,
    exchange as exchange_cli,
    model as model_cli,
    order as order_cli,
    portfolio as portfolio_cli,
    risk as risk_cli,
    stream as stream_cli,
    trade as trade_cli,
)
from system1.core.logging import configure_logging
from system1.services import ModelService, RiskService

PLANNED_GROUPS = "exchange, data, model, trade, order, backtest, portfolio, risk, config, api, db, stream"

app = typer.Typer(
    name="s1",
    help=(
        "System 1 Trading Platform CLI. "
        f"Planned command groups: {PLANNED_GROUPS}."
    ),
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(config_cli.app, name="config")
app.add_typer(db_cli.app, name="db")
app.add_typer(exchange_cli.app, name="exchange")
app.add_typer(stream_cli.app, name="stream")
app.add_typer(data_cli.app, name="data")
app.add_typer(model_cli.app, name="model")
app.add_typer(trade_cli.app, name="trade")
app.add_typer(order_cli.app, name="order")
app.add_typer(backtest_cli.app, name="backtest")
app.add_typer(portfolio_cli.app, name="portfolio")
app.add_typer(risk_cli.app, name="risk")


@app.callback(invoke_without_command=True)
def root(
    version: bool = typer.Option(False, "--version", help="Show the package version and exit."),
    config: str | None = typer.Option(
        None, "--config", help="Configuration profile to load (development or production)."
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON logs."),
) -> None:
    configure_logging(level=log_level, json_output=json_output)
    if config:
        os.environ["SYSTEM1_ENVIRONMENT"] = config
    if version:
        typer.echo(f"system1 {__version__}")
        raise typer.Exit()


@app.command("status")
def status(
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Show operational dashboard (SYSTEM 1 / ACCOUNT / RISK)."""
    from system1.core.settings import load_settings
    
    settings = load_settings()
    
    # SYSTEM 1 section
    model_service = ModelService()
    active_model = model_service.registry.active_record()
    
    system1_info = {
        "model": {
            "active": active_model is not None,
            "name": active_model.name if active_model else None,
            "version": active_model.version if active_model else None,
            "feature_version": active_model.feature_version if active_model else None,
            "status": active_model.status if active_model else "none",
        },
        "trading_mode": settings.trading.mode,
        "live_authorized": settings.trading.live_authorized,
        "default_timeframe": settings.trading.default_timeframe,
        "max_open_positions": settings.trading.max_open_positions,
    }
    
    # ACCOUNT section — all values are computed from SQLite trades + marks.
    risk_service = RiskService()
    risk_status = risk_service.status()
    account_info = {
        "balance": risk_status["balance"],
        "equity": risk_status["equity"],
        "exposure": risk_status["exposure"],
        "unrealized_pnl": risk_status["unrealized_pnl"],
        "realized_pnl": risk_status["realized_pnl"],
        "open_positions": risk_status["open_positions"],
        "total_trades": risk_status["total_trades"],
    }

    # RISK section
    risk_info = {
        "kill_switch": risk_status.get("kill_switch", {}),
        "limits": risk_status.get("limits", {}),
        "daily_loss_pct": risk_status.get("daily_loss_pct", "0"),
        "max_drawdown_pct": risk_status.get("drawdown_pct", 0),
        "daily_loss_limit": risk_status.get("limits", {}).get("max_daily_loss_pct", 0),
        "max_drawdown_limit": risk_status.get("limits", {}).get("max_drawdown_pct", 0),
    }
    
    # EXCHANGE section
    exchange_info = {
        "name": settings.exchange.name,
        "testnet": settings.exchange.testnet,
        "market_type": settings.exchange.market_type,
        "connected": False,  # Would check actual connection in real impl
    }
    
    dashboard = {
        "system1": system1_info,
        "account": account_info,
        "risk": risk_info,
        "exchange": exchange_info,
        "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    
    if json_output:
        typer.echo(json.dumps(dashboard, indent=2))
    else:
        # Pretty print
        typer.echo("═" * 60)
        typer.echo("           SYSTEM 1 TRADING PLATFORM — STATUS")
        typer.echo("═" * 60)
        typer.echo()
        typer.echo("┌─ SYSTEM 1 ─────────────────────────────────────────────┐")
        m = system1_info["model"]
        typer.echo(f"│ Model:        {m['name'] or 'none':<12} Version: {m['version'] or 'none':<8} │")
        typer.echo(f"│ Feature ver:  {m['feature_version'] or 'none':<12} Status:  {m['status'] or 'none':<12} │")
        typer.echo(f"│ Mode:         {system1_info['trading_mode']:<12} Live auth: {str(system1_info['live_authorized']).lower():<8} │")
        typer.echo(f"│ Timeframe:    {system1_info['default_timeframe']:<12} Max pos: {system1_info['max_open_positions']:<8} │")
        typer.echo("└──────────────────────────────────────────────────────────┘")
        typer.echo()
        typer.echo("┌─ ACCOUNT ──────────────────────────────────────────────┐")
        typer.echo(f"│ Balance:      ${float(account_info['balance']):>12.2f}  Equity:  ${float(account_info['equity']):>12.2f} │")
        typer.echo(f"│ Exposure:     ${float(account_info['exposure']):>12.2f}  Unrl PnL: ${float(account_info['unrealized_pnl']):>12.2f} │")
        typer.echo(f"│ Realized PnL: ${float(account_info['realized_pnl']):>12.2f}  Open pos: {account_info['open_positions']:>12} │")
        typer.echo("└──────────────────────────────────────────────────────────┘")
        typer.echo()
        typer.echo("┌─ RISK ─────────────────────────────────────────────────┐")
        ks = risk_info["kill_switch"]
        ks_status = "ACTIVE" if ks.get("active") else "inactive"
        typer.echo(f"│ Kill Switch:  {ks_status:<12} Reason: {ks.get('reason') or 'none':<20} │")
        typer.echo(
            f"│ Daily loss: {float(risk_info['daily_loss_pct']):>6.2f}%"
            f"  Drawdown: {float(risk_info['max_drawdown_pct']):>6.2f}% │"
        )
        typer.echo("└──────────────────────────────────────────────────────────┘")
        typer.echo()
        typer.echo("┌─ EXCHANGE ─────────────────────────────────────────────┐")
        typer.echo(f"│ {exchange_info['name']:<12} Testnet: {str(exchange_info['testnet']).lower():<5}  Type: {exchange_info['market_type']:<8}  │")
        typer.echo("└──────────────────────────────────────────────────────────┘")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
