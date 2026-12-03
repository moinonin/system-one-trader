"""CLI contract tests for ``s1`` and ``s1 config``."""
from __future__ import annotations

import json
import os

import pytest
from typer.testing import CliRunner

from system1.cli.app import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "system1 0.1.0" in result.stdout


def test_root_help_lists_planned_groups() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for group in ("exchange", "data", "model", "trade", "order", "backtest", "portfolio", "risk", "config", "api"):
        assert group in result.stdout


def test_config_show_defaults_to_paper() -> None:
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["trading"]["mode"] == "paper"
    assert payload["application"]["environment"] == "development"


def test_config_show_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_EXCHANGE__API_KEY", "super-secret-key")
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0
    assert "REDACTED" in result.stdout
    assert "super-secret-key" not in result.stdout


def test_environment_override_is_reflected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_TRADING__MODE", "live")
    monkeypatch.setenv("SYSTEM1_TRADING__LIVE_AUTHORIZED", "true")
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["trading"]["mode"] == "live"


def test_invalid_config_validate_exits_non_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_TRADING__MODE", "invalid")
    result = runner.invoke(app, ["config", "validate"])
    assert result.exit_code == 2
    assert "INVALID_CONFIG" in result.stdout


def test_valid_config_validate_exits_zero() -> None:
    result = runner.invoke(app, ["config", "validate"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["status"] == "valid"
