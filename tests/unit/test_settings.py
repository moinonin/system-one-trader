"""Configuration precedence, defaults, validation, and redaction tests."""
from __future__ import annotations

import json
import os

import pytest
from pydantic import ValidationError

from system1.core.settings import load_settings, redacted_config


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)


def test_defaults_are_paper_and_not_live_authorized() -> None:
    settings = load_settings()
    assert settings.trading.mode == "paper"
    assert settings.trading.live_authorized is False
    assert settings.application.environment == "development"
    assert settings.exchange.testnet is False


def test_production_profile_overrides_defaults() -> None:
    settings = load_settings("production")
    assert settings.application.environment == "production"
    assert settings.exchange.testnet is False
    assert settings.trading.mode == "paper"


def test_environment_overrides_profile_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_TRADING__MODE", "live")
    monkeypatch.setenv("SYSTEM1_TRADING__LIVE_AUTHORIZED", "true")
    monkeypatch.setenv("SYSTEM1_TRADING__DEFAULT_STAKE", "250")
    settings = load_settings("development")
    assert settings.trading.mode == "live"
    assert settings.trading.default_stake == 250.0


def test_live_mode_without_authorization_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_TRADING__MODE", "live")
    with pytest.raises(ValidationError):
        load_settings()


def test_invalid_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_TRADING__MODE", "invalid")
    with pytest.raises(ValidationError):
        load_settings()


def test_default_symbols_are_usdc_perps() -> None:
    settings = load_settings()
    symbols = settings.trading.symbols
    assert len(symbols) >= 20
    assert len(symbols) == len(set(symbols))
    assert all(symbol.endswith("/USDC:USDC") for symbol in symbols)
    for required in ("BTC/USDC:USDC", "ETH/USDC:USDC", "SOL/USDC:USDC", "AAVE/USDC:USDC", "XRP/USDC:USDC"):
        assert required in symbols


def test_symbols_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "SYSTEM1_TRADING__SYMBOLS",
        '["BTC/USDC:USDC","XRP/USDC:USDC"]',
    )
    settings = load_settings()
    assert settings.trading.symbols == ["BTC/USDC:USDC", "XRP/USDC:USDC"]


def test_invalid_symbol_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_TRADING__SYMBOLS", '["NOTAPAIR"]')
    with pytest.raises(ValidationError):
        load_settings()


def test_secrets_are_redacted_and_never_serialized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_EXCHANGE__API_KEY", "super-secret-key")
    monkeypatch.setenv("SYSTEM1_EXCHANGE__API_SECRET", "super-secret-value")
    settings = load_settings()
    dumped = redacted_config(settings)
    serialized = json.dumps(dumped)
    assert dumped["exchange"]["api_key"] == "REDACTED"
    assert dumped["exchange"]["api_secret"] == "REDACTED"
    assert "super-secret-key" not in serialized
    assert "super-secret-value" not in serialized
