"""Hyperliquid exchange support: settings, ccxt wiring, adapter selection."""
from __future__ import annotations

import asyncio
import json
import os

import pytest
from pydantic import ValidationError

from system1.core.exceptions import ConfigurationError
from system1.core.settings import ExchangeSettings, load_settings, redacted_config
from system1.exchange import (
    BybitAdapter,
    CCXTClient,
    HyperliquidAdapter,
    build_adapter,
    build_ccxt_client,
)
from system1.exchange.bybit import BybitAdapter as BybitAdapterDirect


@pytest.fixture(autouse=True)
def clean_system1_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)


# --- Settings parsing -------------------------------------------------------


def test_wallet_credentials_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_EXCHANGE__NAME", "hyperliquid")
    monkeypatch.setenv("SYSTEM1_EXCHANGE__WALLET_ADDRESS", "0xwallet")
    monkeypatch.setenv("SYSTEM1_EXCHANGE__PRIVATE_KEY", "0xkey")
    monkeypatch.setenv(
        "SYSTEM1_EXCHANGE__CCXT_CONFIG",
        json.dumps({"options": {"vaultAddress": "HL:123"}, "rateLimit": 500}),
    )
    exchange = load_settings().exchange
    assert exchange.name == "hyperliquid"
    assert exchange.wallet_address.get_secret_value() == "0xwallet"
    assert exchange.private_key.get_secret_value() == "0xkey"
    assert exchange.ccxt_config["options"]["vaultAddress"] == "HL:123"
    assert exchange.ccxt_config["rateLimit"] == 500


def test_freqtrade_style_camelcase_aliases() -> None:
    exchange = ExchangeSettings.model_validate(
        {
            "name": "hyperliquid",
            "walletAddress": "0xwallet",
            "privatekey": "0xkey",
        }
    )
    assert exchange.wallet_address.get_secret_value() == "0xwallet"
    assert exchange.private_key.get_secret_value() == "0xkey"


def test_empty_credential_strings_are_unset() -> None:
    exchange = ExchangeSettings.model_validate(
        {"name": "hyperliquid", "wallet_address": "", "private_key": ""}
    )
    assert exchange.wallet_address is not None
    assert exchange.private_key is not None
    assert exchange.live_credentials_present is False


def test_live_credentials_are_exchange_aware() -> None:
    wallet_only = ExchangeSettings.model_validate(
        {"name": "hyperliquid", "walletAddress": "0xw", "privatekey": "0xk"}
    )
    assert wallet_only.live_credentials_present is True

    keys_only_for_hl = ExchangeSettings.model_validate(
        {"name": "hyperliquid", "api_key": "k", "api_secret": "s"}
    )
    assert keys_only_for_hl.live_credentials_present is False

    keys_for_bybit = ExchangeSettings.model_validate(
        {"name": "bybit", "api_key": "k", "api_secret": "s"}
    )
    assert keys_for_bybit.live_credentials_present is True


def test_secrets_never_leak_into_redacted_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_EXCHANGE__NAME", "hyperliquid")
    monkeypatch.setenv("SYSTEM1_EXCHANGE__PRIVATE_KEY", "super-secret-key")
    monkeypatch.setenv(
        "SYSTEM1_EXCHANGE__CCXT_CONFIG",
        json.dumps(
            {
                "options": {"vaultAddress": "HL:123", "privateKey": "nested-secret"},
                "apiKey": "nested-api-key",
            }
        ),
    )
    dumped = redacted_config(load_settings())
    serialized = json.dumps(dumped)
    assert dumped["exchange"]["private_key"] == "REDACTED"
    assert dumped["exchange"]["ccxt_config"]["options"]["privateKey"] == "REDACTED"
    assert dumped["exchange"]["ccxt_config"]["apiKey"] == "REDACTED"
    # Non-secret passthrough stays inspectable (wallet addresses are public).
    assert dumped["exchange"]["ccxt_config"]["options"]["vaultAddress"] == "HL:123"
    assert "super-secret-key" not in serialized
    assert "nested-secret" not in serialized
    assert "nested-api-key" not in serialized


# --- CCXT client wiring -----------------------------------------------------


def test_exchange_config_defaults_unchanged_for_bybit() -> None:
    client = CCXTClient(exchange_name="bybit", api_key="k", api_secret="s")
    config = client.exchange_config()
    assert config["apiKey"] == "k"
    assert config["secret"] == "s"
    assert config["enableRateLimit"] is True
    assert config["options"]["defaultType"] == "linear"
    assert "walletAddress" not in config
    assert "privateKey" not in config


def test_exchange_config_carries_wallet_credentials_and_passthrough() -> None:
    client = CCXTClient(
        exchange_name="hyperliquid",
        market_type="linear",
        wallet_address="0xwallet",
        private_key="0xkey",
        ccxt_config={
            "options": {"vaultAddress": "0x" + "12" * 20},
            "enableRateLimit": True,
            "rateLimit": 500,
        },
    )
    config = client.exchange_config()
    assert config["walletAddress"] == "0xwallet"
    assert config["privateKey"] == "0xkey"
    assert config["rateLimit"] == 500
    # Deep merge: user options must not wipe the built-in defaults.
    assert config["options"]["defaultType"] == "linear"
    assert config["options"]["adjustForTimeDifference"] is True
    assert config["options"]["vaultAddress"] == "0x" + "12" * 20


def test_ccxt_config_passthrough_overrides_defaults() -> None:
    client = CCXTClient(exchange_name="hyperliquid", timeout_ms=20_000, ccxt_config={"timeout": 5_000})
    assert client.exchange_config()["timeout"] == 5_000


async def test_vault_name_is_rejected_before_signing() -> None:
    # A vault NAME is not hex; ccxt folds vaultAddress into the signed action
    # hash, so it would crash mid-order with a cryptic base-16 error. Reject
    # it when the ccxt config is built instead.
    client = CCXTClient(
        exchange_name="hyperliquid",
        ccxt_config={"options": {"vaultAddress": "HL:my-vault"}},
    )
    with pytest.raises(ConfigurationError, match="not an EVM address"):
        client.exchange_config()


def test_vault_address_ui_form_is_normalized() -> None:
    # The Hyperliquid UI displays vault addresses as 'HL:0x...'; ccxt needs
    # the bare hex address, so the prefix is stripped.
    vault = "0x" + "ab" * 20
    client = CCXTClient(
        exchange_name="hyperliquid",
        ccxt_config={"options": {"vaultAddress": f"HL:{vault}"}},
    )
    assert client.exchange_config()["options"]["vaultAddress"] == vault
    client = CCXTClient(exchange_name="hyperliquid", ccxt_config={"options": {"vaultAddress": vault}})
    assert client.exchange_config()["options"]["vaultAddress"] == vault


def test_null_yaml_placeholders_do_not_wipe_builtins() -> None:
    # `options:` with only comments parses as None; it must be treated as
    # unset instead of replacing the built-in options dict (regression:
    # ccxt crashed assigning into options['networksById'] = ... on None).
    client = CCXTClient(
        exchange_name="hyperliquid",
        ccxt_config={"options": None, "enableRateLimit": True, "rateLimit": 500},
    )
    config = client.exchange_config()
    assert config["options"]["defaultType"] == "linear"
    assert config["options"]["adjustForTimeDifference"] is True
    assert config["rateLimit"] == 500
    assert config["enableRateLimit"] is True


def test_build_ccxt_client_reads_hyperliquid_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM1_EXCHANGE__NAME", "hyperliquid")
    monkeypatch.setenv("SYSTEM1_EXCHANGE__WALLET_ADDRESS", "0xwallet")
    monkeypatch.setenv("SYSTEM1_EXCHANGE__PRIVATE_KEY", "0xkey")
    monkeypatch.setenv(
        "SYSTEM1_EXCHANGE__CCXT_CONFIG",
        json.dumps({"options": {"vaultAddress": "HL:0x" + "34" * 20}}),
    )
    client = asyncio.run(build_ccxt_client())
    assert client.exchange_name == "hyperliquid"
    assert client.wallet_address == "0xwallet"
    assert client.private_key == "0xkey"
    config = client.exchange_config()
    assert config["options"]["vaultAddress"] == "0x" + "34" * 20


# --- Adapter selection ------------------------------------------------------


def test_build_adapter_selects_by_exchange_name() -> None:
    hl = build_adapter(CCXTClient(exchange_name="hyperliquid"))
    assert isinstance(hl, HyperliquidAdapter)
    assert hl.name == "hyperliquid"

    bybit = build_adapter(CCXTClient(exchange_name="bybit"))
    assert isinstance(bybit, BybitAdapter)
    assert bybit.name == "bybit"


def test_build_adapter_rejects_unknown_exchange() -> None:
    with pytest.raises(ConfigurationError, match="no exchange adapter"):
        build_adapter(CCXTClient(exchange_name="kraken"))


def test_hyperliquid_adapter_inherits_ccxt_surface() -> None:
    assert issubclass(HyperliquidAdapter, BybitAdapterDirect)
    adapter = HyperliquidAdapter(CCXTClient(exchange_name="hyperliquid"))
    assert adapter.testnet is True
