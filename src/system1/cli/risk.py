"""Risk CLI commands (Sprint 8)."""
from __future__ import annotations

import json

import typer

from system1.cli.output import emit, output_format_option, render
from system1.services import RiskService

app = typer.Typer(help="Risk management.")


@app.command("status")
def risk_status(
    output_format: str = output_format_option(),
) -> None:
    """Show risk status and limits."""
    service = RiskService()
    status = service.status()
    render(status, output_format, title="Risk Status")


@app.command("configure")
def risk_configure(
    max_daily_loss_pct: float | None = typer.Option(None, "--set-max-daily-loss"),
    max_open_positions: int | None = typer.Option(None, "--set-max-open"),
    max_stake_per_trade: float | None = typer.Option(None, "--set-max-stake"),
    max_total_exposure_pct: float | None = typer.Option(None, "--set-max-exposure"),
    max_leverage: float | None = typer.Option(None, "--set-max-leverage"),
    min_confidence: float | None = typer.Option(None, "--set-min-confidence"),
    min_expected_return: float | None = typer.Option(None, "--set-min-return"),
    min_reward_risk: float | None = typer.Option(None, "--set-min-rr"),
    max_consecutive_losses: int | None = typer.Option(None, "--set-max-losses"),
    max_exposure_per_pair_pct: float | None = typer.Option(None, "--set-pair-exposure"),
    liquidation_buffer_pct: float | None = typer.Option(None, "--set-liquidation-buffer"),
    max_order_size: float | None = typer.Option(None, "--set-max-order"),
    enable_kill_switch: bool | None = typer.Option(None, "--set-kill-switch"),
    allow_emergency_liquidation: bool | None = typer.Option(None, "--set-emergency-liquidation"),
) -> None:
    """Configure risk limits (persisted for all running processes)."""
    service = RiskService()
    candidates = {
        "max_daily_loss_pct": max_daily_loss_pct,
        "max_open_positions": max_open_positions,
        "max_stake_per_trade": max_stake_per_trade,
        "max_total_exposure_pct": max_total_exposure_pct,
        "max_leverage": max_leverage,
        "min_confidence": min_confidence,
        "min_expected_return": min_expected_return,
        "min_reward_risk": min_reward_risk,
        "max_consecutive_losses": max_consecutive_losses,
        "max_exposure_per_pair_pct": max_exposure_per_pair_pct,
        "liquidation_buffer_pct": liquidation_buffer_pct,
        "max_order_size": max_order_size,
        "enable_kill_switch": enable_kill_switch,
        "allow_emergency_liquidation": allow_emergency_liquidation,
    }
    kwargs = {key: value for key, value in candidates.items() if value is not None}
    result = service.configure(**kwargs)
    typer.echo(json.dumps(result, indent=2))


@app.command("halt")
def risk_halt(
    reason: str = typer.Option("operator request", "--reason"),
) -> None:
    """Activate kill switch."""
    service = RiskService()
    state = service.halt(reason)
    typer.echo(json.dumps(state, indent=2))


@app.command("resume")
def risk_resume(
    confirm: bool = typer.Option(False, "--confirm"),
) -> None:
    """Deactivate kill switch."""
    service = RiskService()
    state = service.resume(confirm)
    typer.echo(json.dumps(state, indent=2))


@app.command("reset-overrides")
def risk_reset_overrides(
    fields: list[str] | None = typer.Option(
        None,
        "--field",
        help=(
            "Limit field to release back to config/default.yaml "
            "(repeatable). Omit to release every pinned field."
        ),
    ),
) -> None:
    """Release pinned risk limits so they follow config/default.yaml again."""
    service = RiskService()
    result = service.reset_overrides(fields)
    typer.echo(json.dumps(result, indent=2))


@app.command("lock")
def risk_lock(
    symbol: str = typer.Option(..., "--symbol", help="Symbol to lock, e.g. BTC/USDT:USDT."),
    reason: str = typer.Option("", "--reason", help="Why the pair is restricted."),
    hours: float | None = typer.Option(
        None, "--hours", help="Auto-expire after N hours (omit for a permanent lock)."
    ),
) -> None:
    """Block new entries for a symbol (pair lock)."""
    service = RiskService()
    result = service.lock_pair(symbol, reason=reason, hours=hours)
    typer.echo(json.dumps(result, indent=2))


@app.command("unlock")
def risk_unlock(
    symbol: str | None = typer.Option(
        None, "--symbol", help="Symbol to unlock (omit to clear every lock)."
    ),
) -> None:
    """Remove pair locks."""
    service = RiskService()
    result = service.unlock_pair(symbol)
    typer.echo(json.dumps(result, indent=2))


@app.command("locks")
def risk_locks(
    output_format: str = output_format_option(),
) -> None:
    """List active pair locks."""
    service = RiskService()
    locks = service.pair_locks()
    rows = locks if isinstance(locks, list) else [locks]
    emit(
        {"locks": rows},
        "locks",
        output_format,
        summary=f"{len(rows)} pair locks",
    )