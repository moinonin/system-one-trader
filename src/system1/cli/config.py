"""``s1 config`` commands: show and validate resolved configuration."""
from __future__ import annotations

import json

import typer
from pydantic import ValidationError

from system1.core.settings import load_settings, redacted_config

app = typer.Typer(help="Inspect and validate configuration.")


def _fail(message: str) -> None:
    typer.echo(json.dumps({"error": {"code": "INVALID_CONFIG", "message": message}}))
    raise typer.Exit(code=2)


@app.command("show")
def config_show() -> None:
    """Print the resolved configuration with secrets redacted."""
    try:
        settings = load_settings()
    except (ValidationError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(redacted_config(settings), indent=2, sort_keys=True))


@app.command("validate")
def config_validate() -> None:
    """Validate the resolved configuration, exiting non-zero on failure."""
    try:
        settings = load_settings()
    except (ValidationError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(
        json.dumps(
            {
                "status": "valid",
                "environment": settings.application.environment,
                "trading_mode": settings.trading.mode,
            }
        )
    )
