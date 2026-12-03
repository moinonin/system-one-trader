# Sprint 01 — Package scaffold, configuration, core primitives

**Date:** 2026-12-01
**Spec phase:** §21 Phase 1 (scaffold/config/core only; Bybit + persistence follow in Sprints 2–4)
**Status:** Complete

## Githeri contract artifacts

- Contract: `.githeri/specs/sprint_1_cli_scaffold.spec.yaml` — approved by `opencode`.
- Plan: `.githeri/plans/sprint_1_cli_scaffold.plan.md`.
- `githeri verify-exec` (with `PYTHONPATH=src`): `spec_validation` PASS, `plan_structure` PASS, `path_integrity` PASS, `embedded_python_static` PASS.
- `githeri_verify_drift`: passed; no declared API endpoints this sprint (CLI-only).
- `githeri_audit_report`: 1 active spec, 0 missing endpoints.

## Files created or modified

| Path | Purpose |
| --- | --- |
| `pyproject.toml` | `system1` package, `s1` console script, dependency set, pytest config |
| `src/system1/__init__.py` | Package version `0.1.0` |
| `src/system1/__main__.py` | `python3 -m system1` entrypoint |
| `src/system1/core/__init__.py` | Core re-exports |
| `src/system1/core/enums.py` | `TradingMode`, `OrderSide`, `OrderType`, `OrderStatus`, `EntryAction`, `PositionAction`, `Timeframe` |
| `src/system1/core/types.py` | `Symbol`, `TimeframeName`, `TimestampMs`, `Money` aliases |
| `src/system1/core/exceptions.py` | `System1Error` hierarchy (config, exchange, data, model, risk, execution, persistence) |
| `src/system1/core/events.py` | `Event` dataclass and async `EventBus` with per-subscriber queues and `drain()` |
| `src/system1/core/settings.py` | Typed settings, YAML profiles, env overrides, live-mode guard, secret redaction |
| `src/system1/core/logging.py` | structlog JSON/pretty configuration |
| `src/system1/cli/__init__.py` | CLI package marker |
| `src/system1/cli/app.py` | Root Typer app, global `--version/--config/--log-level/--json` |
| `src/system1/cli/config.py` | `s1 config show`, `s1 config validate` |
| `src/system1/services/__init__.py` | Service package marker |
| `src/system1/services/container.py` | `ServiceContainer` dependency-injection container |
| `config/default.yaml` | Full default profile (paper mode) |
| `config/development.yaml` | Development overlay (testnet) |
| `config/production.yaml` | Production overlay (mainnet, paper mode) |
| `.env.example` | Documented environment variables, no secrets |
| `tests/conftest.py` | Adds `src/` to `sys.path` for src-layout imports |
| `tests/unit/test_settings.py` | Defaults, precedence, live guard, invalid values, redaction |
| `tests/unit/test_events.py` | Publish/subscribe, drain, subscriber isolation |
| `tests/unit/test_import_boundary.py` | AST check that `system1.core` imports no CLI/UI library |
| `tests/cli/test_config.py` | Version, help groups, config show/validate, env override, redaction |
| `docs/CLI.md` | Command reference for the commands that exist today |

## Architectural decisions

1. **`src/system1/` is the platform; `trader_s1/` stays untouched.** The existing calibrated model package remains the System 1 implementation and will be adapted behind `System1Model` in Sprint 6.
2. **Environment variables beat YAML.** `Settings.settings_customise_sources` returns `(env_settings, init_settings, ...)` because pydantic-settings otherwise gives constructor kwargs priority over env.
3. **Live mode is guarded at the settings layer.** `TradingSettings` rejects `mode=live` unless `live_authorized=true`, so no CLI path can bypass it.
4. **Secrets are `SecretStr` end to end.** `redacted_config` replaces set values with `REDACTED`; raw values never reach stdout or logs.
5. **CLI imports are quarantined.** `system1.core` imports only stdlib/Pydantic/YAML/structlog; an AST test enforces the boundary.
6. **Command groups are added only when implemented.** Root help names the planned groups, but only `config` is mounted.

## Implemented functionality

```bash
s1 --version                    # system1 0.1.0
s1 --help                       # lists planned groups: exchange, data, model, ...
s1 config show                  # resolved config, secrets redacted
s1 config validate              # exits 0 when valid, 2 with JSON error when invalid
```

- Precedence verified: `SYSTEM1_TRADING__MODE` overrides `development.yaml`, which overrides `default.yaml`.
- Nested overrides supported, e.g. `SYSTEM1_EXCHANGE__API_KEY`, `SYSTEM1_TRADING__DEFAULT_STAKE`.
- Default `trading.mode` is `paper`; `exchange.testnet` is `true` in development.
- Invalid profile values produce a JSON error envelope with the failing field.

## Test results

```
python3 -m pytest -q
22 passed in 21.55s
```

Includes the pre-existing `tests/test_trader_s1.py` (calibrated artifact inference, leakage, physics) plus the new Sprint 1 unit and CLI tests.

Manual verification:

```
PYTHONPATH=src python3 -m system1 --version          -> system1 0.1.0
PYTHONPATH=src python3 -m system1 config validate    -> {"status": "valid", ...}
SYSTEM1_EXCHANGE__API_KEY=super-secret ... show      -> "api_key": "REDACTED"
SYSTEM1_TRADING__MODE=invalid ... validate           -> exit 2, INVALID_CONFIG
```

## Known limitations

- Only the `config` command group exists; all other groups are named in help but intentionally unmounted.
- No database, exchange adapter, or market-data code yet (Sprints 2–4).
- The full dependency set is declared in `pyproject.toml`; the local venv used for this sprint has only the packages needed to run the suite (typer, rich, pydantic, pydantic-settings, pyyaml, structlog, numpy, scikit-learn, httpx, pytest, pytest-asyncio).
- Target is Python `>=3.11` (current venv 3.11.13); the spec recommends 3.12+.
- `--config` selects a YAML profile by name; it does not yet accept an arbitrary file path.

## Remaining tasks

- Sprint 2: SQLAlchemy models for all 14 spec tables, Alembic migrations, repositories, `s1 db init/upgrade/status`.
- Sprint 3: `ExchangeAdapter` ABC, CCXT Bybit REST adapter, `s1 exchange ...` commands.
- Sprint 4: Bybit WebSocket streams and wire `EventBus` to live market events.
