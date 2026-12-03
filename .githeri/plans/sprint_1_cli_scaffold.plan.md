### Stage 1: Target Localization & Precondition Inspection

Read-only inspection commands (run before editing):

```bash
pwd
ls -la
find . -maxdepth 2 -type f | sort
sed -n '1,120p' docs/SPRINTS.md
sed -n '1,80p' README.md
test -d trader_s1 && echo "trader_s1 preserved"
test ! -d src && echo "src absent: safe to scaffold"
git status 2>/dev/null || true
```

The existing `trader_s1/` package is untouched. All new platform code lives under `src/system1/`.

Files created in this sprint:

- Create `pyproject.toml`
- Create `src/system1/__init__.py`
- Create `src/system1/__main__.py`
- Create `src/system1/core/__init__.py`
- Create `src/system1/core/enums.py`
- Create `src/system1/core/types.py`
- Create `src/system1/core/exceptions.py`
- Create `src/system1/core/events.py`
- Create `src/system1/core/settings.py`
- Create `src/system1/core/logging.py`
- Create `src/system1/cli/__init__.py`
- Create `src/system1/cli/app.py`
- Create `src/system1/cli/config.py`
- Create `src/system1/services/__init__.py`
- Create `src/system1/services/container.py`
- Create `config/default.yaml`
- Create `config/development.yaml`
- Create `config/production.yaml`
- Create `.env.example`
- Create `tests/conftest.py`
- Create `tests/unit/test_settings.py`
- Create `tests/unit/test_events.py`
- Create `tests/unit/test_import_boundary.py`
- Create `tests/cli/test_config.py`
- Create `docs/reports/sprint-01.md`

### Stage 2: Core Implementation & Surgical Patch

`src/system1/core/settings.py` — typed settings with the required precedence chain, nested env overrides, strict mode validation, and redaction:

```python
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REDACTED = "REDACTED"
CONFIG_ROOT = Path(__file__).resolve().parents[3] / "config"

class ApplicationSettings(BaseModel):
    name: str = "system1"
    environment: Literal["development", "production", "test"] = "development"
    timezone: str = "UTC"

class ExchangeSettings(BaseModel):
    name: str = "bybit"
    market_type: Literal["linear", "spot"] = "linear"
    testnet: bool = True
    api_key: SecretStr | None = None
    api_secret: SecretStr | None = None

class TradingSettings(BaseModel):
    mode: Literal["paper", "live"] = "paper"
    live_authorized: bool = False
    default_leverage: float = Field(default=1.0, ge=1.0, le=50.0)
    default_stake: float = Field(default=100.0, gt=0)
    max_open_positions: int = Field(default=3, ge=0)
    default_timeframe: str = "15m"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SYSTEM1_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    application: ApplicationSettings = Field(default_factory=ApplicationSettings)
    exchange: ExchangeSettings = Field(default_factory=ExchangeSettings)
    trading: TradingSettings = Field(default_factory=TradingSettings)

    @field_validator("trading")
    @classmethod
    def live_requires_authorization(cls, value: TradingSettings) -> TradingSettings:
        if value.mode == "live" and not value.live_authorized:
            raise ValueError("trading.mode=live requires trading.live_authorized=true")
        return value

def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged

def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data

def load_settings(profile: str | None = None) -> Settings:
    profile = profile or os.environ.get("SYSTEM1_ENVIRONMENT", "development")
    payload = _read_yaml(CONFIG_ROOT / "default.yaml")
    if profile != "default":
        payload = _deep_merge(payload, _read_yaml(CONFIG_ROOT / f"{profile}.yaml"))
    return Settings(**payload)

def redacted_config(settings: Settings) -> dict[str, Any]:
    data = settings.model_dump(mode="json")
    exchange = data.setdefault("exchange", {})
    for key in ("api_key", "api_secret"):
        if exchange.get(key):
            exchange[key] = REDACTED
    return data
```

`src/system1/cli/config.py` — commands resolve settings and never contain trading logic:

```python
from __future__ import annotations

import json

import typer
from pydantic import ValidationError

from system1.core.settings import load_settings, redacted_config

app = typer.Typer(help="Inspect and validate configuration.")

@app.command("show")
def config_show() -> None:
    settings = load_settings()
    typer.echo(json.dumps(redacted_config(settings), indent=2, sort_keys=True))

@app.command("validate")
def config_validate() -> None:
    try:
        settings = load_settings()
    except (ValidationError, ValueError) as exc:
        typer.echo(json.dumps({"error": {"code": "INVALID_CONFIG", "message": str(exc)}}))
        raise typer.Exit(code=2)
    typer.echo(json.dumps({"status": "valid", "environment": settings.application.environment}))
```

`src/system1/cli/app.py` — root Typer app with global options and planned groups listed in help:

```python
from __future__ import annotations

import typer

from system1.cli import config as config_cli

PLANNED_GROUPS = "exchange, data, model, trade, order, backtest, portfolio, risk, config, api"

app = typer.Typer(
    name="s1",
    help=f"System 1 Trading Platform CLI. Planned groups: {PLANNED_GROUPS}.",
    no_args_is_help=True,
)
app.add_typer(config_cli.app, name="config")

@app.callback()
def root(
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    if version:
        typer.echo("system1 0.1.0")
        raise typer.Exit()

def main() -> None:
    app()

if __name__ == "__main__":
    main()
```

`src/system1/__main__.py`:

```python
from system1.cli.app import main

if __name__ == "__main__":
    main()
```

`src/system1/core/events.py` — async pub/sub with per-subscriber queues and graceful drain:

```python
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

@dataclass(frozen=True)
class Event:
    name: str
    payload: dict[str, Any] = field(default_factory=dict)
    occurred_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[Event]]] = {}
        self._closed = False

    def subscribe(self, name: str) -> asyncio.Queue[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._subscribers.setdefault(name, []).append(queue)
        return queue

    async def publish(self, event: Event) -> None:
        if self._closed:
            raise RuntimeError("event bus is closed")
        for queue in list(self._subscribers.get(event.name, [])):
            await queue.put(event)

    async def drain(self) -> None:
        self._closed = True
        for queues in self._subscribers.values():
            for queue in queues:
                while not queue.empty():
                    queue.get_nowait()
```

`src/system1/core/exceptions.py`, `src/system1/core/enums.py`, `src/system1/core/types.py`, `src/system1/core/logging.py`, and `src/system1/services/container.py` follow the same pattern: small, typed, and free of CLI imports.

### Stage 3: Integration & Edge-Case Handling

- `system1/core` imports only stdlib, pydantic, pydantic-settings, yaml, and structlog; `typer`/`rich` are confined to `system1/cli`.
- `load_settings` merges `default.yaml` then the selected profile, then Pydantic applies `SYSTEM1_*` environment overrides last.
- `trading.mode=live` without `trading.live_authorized=true` raises `ValidationError`, so live mode cannot be enabled accidentally.
- `api_key`/`api_secret` are `SecretStr`, rendered as `REDACTED` by `redacted_config`, and never logged.
- `config validate` exits 2 with a JSON error envelope on invalid configuration.
- `s1 --version` and `python3 -m system1 --version` both work; the root help lists planned command groups.

### Stage 4: Automated Verification & Test Execution

```bash
python3 -m pytest tests/unit tests/cli -q
PYTHONPATH=src python3 -m system1 --version
PYTHONPATH=src python3 -m system1 config show
SYSTEM1_EXCHANGE__API_KEY=super-secret PYTHONPATH=src python3 -m system1 config show
SYSTEM1_TRADING__MODE=invalid PYTHONPATH=src python3 -m system1 config validate
PYTHONPATH=src python3 -m system1 config validate
```

- [ ] `python3 -m pytest tests/unit tests/cli -q` exits 0.
- [ ] `python3 -m system1 --version` prints `system1 0.1.0`.
- [ ] `config show` prints `REDACTED` for a supplied API key and never the raw secret.
- [ ] `config show` reports `"mode": "paper"` by default.
- [ ] `SYSTEM1_TRADING__MODE=invalid config validate` exits 2.
- [ ] The import-boundary test proves `system1.core` imports no `typer`, `rich`, or `system1.cli`.
