"""Database CLI commands (Sprint 2)."""
from __future__ import annotations

import typer

from system1.services import DatabaseService

app = typer.Typer(help="Database management.")


@app.command("init")
def db_init() -> None:
    """Create database tables."""
    service = DatabaseService()
    tables = service.init()
    typer.echo(f"Created {len(tables)} tables: {', '.join(tables)}")


@app.command("upgrade")
def db_upgrade() -> None:
    """Apply the current schema (create missing tables)."""
    service = DatabaseService()
    revision = service.upgrade()
    typer.echo(f"Upgraded to revision {revision}")


@app.command("status")
def db_status() -> None:
    """Show database status and table row counts."""
    import json

    service = DatabaseService()
    status = service.status()
    typer.echo(json.dumps(status, indent=2))