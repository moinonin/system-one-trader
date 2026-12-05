"""Typed configuration with YAML profiles and environment overrides.

Precedence (highest to lowest): environment variables, profile YAML,
``default.yaml``, and code defaults. Secrets are ``SecretStr`` values and are
never rendered raw.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REDACTED = "REDACTED"
CONFIG_ROOT = Path(__file__).resolve().parents[3] / "config"


class ApplicationSettings(BaseModel):
    name: str = "system1"
    environment: Literal["development", "production", "test"] = "development"
    timezone: str = "UTC"


class ExchangeSettings(BaseModel):
    # populate_by_name lets YAML/env use snake_case while accepting the
    # camelCase aliases Freqtrade-style configs use (walletAddress/privateKey).
    model_config = ConfigDict(populate_by_name=True)

    name: str = "bybit"
    market_type: Literal["linear", "spot"] = "linear"
    testnet: bool = True
    api_key: SecretStr | None = None
    api_secret: SecretStr | None = None
    # Hyperliquid signs with an EVM wallet instead of apiKey/secret (ccxt
    # hyperliquid requiredCredentials: walletAddress + privateKey). Vault
    # routing is passed through ccxt_config.options.vaultAddress ("HL:<id>").
    wallet_address: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("wallet_address", "walletAddress"),
    )
    private_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("private_key", "privateKey", "privatekey"),
    )
    # Raw passthrough merged over the client's built-in ccxt config (deep
    # merged, values here win): options.vaultAddress, enableRateLimit,
    # rateLimit, etc. Secrets in here are redacted by redacted_config().
    ccxt_config: dict[str, Any] = Field(default_factory=dict)

    @property
    def live_credentials_present(self) -> bool:
        """Whether the credential pair for the configured exchange is set.

        Hyperliquid (ccxt) signs with walletAddress + privateKey and ignores
        apiKey/secret; every other exchange uses the apiKey/apiSecret pair.
        """
        if self.name.strip().lower() == "hyperliquid":
            return bool(self.wallet_address and self.private_key)
        return bool(self.api_key and self.api_secret)


class TradingSettings(BaseModel):
    mode: Literal["paper", "live"] = "paper"
    live_authorized: bool = False
    default_leverage: float = Field(default=1.0, ge=1.0, le=50.0)
    default_stake: float = Field(default=100.0, gt=0)
    max_open_positions: int = Field(default=3, ge=0)
    default_timeframe: str = "15m"
    # Portfolio concentration guard: max symbols that may open on one closed bar.
    max_entries_per_bar: int = Field(default=3, ge=1)
    # Earliest elapsed time (minutes) at which the Position Head may run.
    min_position_eval_minutes: float = Field(default=15.0, ge=0.0)
    # Consecutive bar-level EXIT decisions required before closing.
    position_exit_confirmations: int = Field(default=2, ge=1)
    # USDC-margined linear-perpetual universe.  Override with
    # SYSTEM1_TRADING__SYMBOLS='["BTC/USDC:USDC"]' or --symbols.
    symbols: list[str] = Field(
        default_factory=lambda: [
            "BTC/USDC:USDC",
            "ETH/USDC:USDC",
            "SOL/USDC:USDC",
            "XRP/USDC:USDC",
            "AAVE/USDC:USDC",
            "BNB/USDC:USDC",
            "DOGE/USDC:USDC",
            "LINK/USDC:USDC",
            "DOT/USDC:USDC",
            "LTC/USDC:USDC",
            "BCH/USDC:USDC",
            "TRX/USDC:USDC",
            "SUI/USDC:USDC",
            "ARB/USDC:USDC",
            "OP/USDC:USDC",
            "INJ/USDC:USDC",
            "SEI/USDC:USDC",
            "UNI/USDC:USDC",
            "FIL/USDC:USDC",
            "ICP/USDC:USDC",
            "HBAR/USDC:USDC",
            "XLM/USDC:USDC",
            "ETC/USDC:USDC",
            "CRV/USDC:USDC",
            "ONDO/USDC:USDC",
            "TAO/USDC:USDC",
        ]
    )

    @model_validator(mode="after")
    def symbols_must_be_well_formed(self) -> "TradingSettings":
        for symbol in self.symbols:
            if not symbol or "/" not in symbol:
                raise ValueError(f"invalid trading symbol: {symbol!r}")
        return self

    @model_validator(mode="after")
    def live_requires_authorization(self) -> "TradingSettings":
        if self.mode == "live" and not self.live_authorized:
            raise ValueError(
                "trading.mode=live requires trading.live_authorized=true "
                "(set SYSTEM1_TRADING__LIVE_AUTHORIZED=true)"
            )
        return self


class System1Settings(BaseModel):
    model: str = "trader_s1_15m"
    # Model-level confidence gate.  A decision whose confidence is below this
    # value is treated as an abstention (``DO_NOTHING``) by the inference
    # engine.  This is the *model* gate and is distinct from
    # ``risk.min_confidence``, which is the *risk-engine* gate applied to an
    # already-produced signal.  Both live and backtest honour this value so
    # the two engines agree on what "confidence threshold" means.
    confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    # Per-inference wall-clock budget in milliseconds.  The shipped default
    # (1000 ms) matches the backtest path; the previous 100 ms default was
    # too tight for the multi-symbol live loop under CPU contention.
    inference_timeout_ms: int = Field(default=1000, gt=0)


class CalibrationSettings(BaseModel):
    """Automatic online recalibration controls."""

    enabled: bool = True
    overlay_ttl_minutes: int = Field(default=1_440, ge=1)
    overlay_cooldown_minutes: int = Field(default=60, ge=1)
    # Rebuild the deployed artifact from the recorded calibration corpus.
    # Off by default in code; config/default.yaml turns it on for `make`.
    rebuild_artifact: bool = False
    rebuild_cooldown_minutes: int = Field(default=360, ge=1)
    rebuild_min_new_observations: int = Field(default=6, ge=1)
    rebuild_timeout_seconds: int = Field(default=1_800, ge=60)


class RiskSettings(BaseModel):
    """Every control required by Spec §5."""

    max_open_positions: int = Field(default=3, ge=0)
    max_stake_per_trade: float = Field(default=100.0, gt=0)
    max_total_exposure_pct: float = Field(default=30.0, ge=0)
    max_leverage: float = Field(default=3.0, ge=1.0, le=125.0)
    max_daily_loss_pct: float = Field(default=2.0, ge=0.0)
    max_drawdown_pct: float = Field(default=10.0, ge=0.0)
    max_consecutive_losses: int = Field(default=5, ge=0)
    # A streak older than this many minutes is treated as stale and resets to
    # zero.  Without it, ``max_consecutive_losses`` blocks every future entry
    # forever once reached (the streak can never reset on its own).
    max_consecutive_loss_cooldown_minutes: int = Field(default=240, ge=0)
    max_exposure_per_pair_pct: float = Field(default=10.0, ge=0)
    min_confidence: float = Field(default=0.48, ge=0.0, le=1.0)
    min_expected_return: float = Field(default=0.0)
    min_reward_risk: float = Field(default=1.0, ge=0.0)
    min_available_balance: float = Field(default=0.0, ge=0.0)
    liquidation_buffer_pct: float = Field(default=5.0, ge=0.0)
    max_order_size: float = Field(default=1000.0, gt=0)
    enable_kill_switch: bool = True
    allow_emergency_liquidation: bool = False


class PaperSettings(BaseModel):
    starting_balance: float = Field(default=10_000.0, gt=0)
    taker_fee: float = Field(default=0.00055, ge=0.0)
    slippage_bps: float = Field(default=2.0, ge=0.0)


class DatabaseSettings(BaseModel):
    url: str = "sqlite:///data/system1.db"


class MarketDataSettings(BaseModel):
    storage: Literal["parquet", "sqlite"] = "parquet"
    directory: str = "data/market"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SYSTEM1_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    application: ApplicationSettings = Field(default_factory=ApplicationSettings)
    exchange: ExchangeSettings = Field(default_factory=ExchangeSettings)
    trading: TradingSettings = Field(default_factory=TradingSettings)
    system1: System1Settings = Field(default_factory=System1Settings)
    calibration: CalibrationSettings = Field(default_factory=CalibrationSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    paper: PaperSettings = Field(default_factory=PaperSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    market_data: MarketDataSettings = Field(default_factory=MarketDataSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        # Environment variables must beat YAML-provided init values.
        return (env_settings, init_settings, dotenv_settings, file_secret_settings)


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
    """Load default.yaml, overlay the selected profile, then apply env overrides."""
    profile = profile or os.environ.get("SYSTEM1_ENVIRONMENT", "development")
    payload = _read_yaml(CONFIG_ROOT / "default.yaml")
    if profile != "default":
        payload = _deep_merge(payload, _read_yaml(CONFIG_ROOT / f"{profile}.yaml"))
    return Settings(**payload)


# Keys inside exchange.ccxt_config whose values must never survive a config
# dump (matched case-insensitively after stripping non-alphanumerics).
_CCXT_SECRET_KEY_RE = re.compile(
    r"^(apikey|apisecret|privatekey|private_?key|secret|key|password|token|mnemonic|seed)$"
)


def _redact_sensitive(mapping: dict[str, Any]) -> dict[str, Any]:
    for key, value in mapping.items():
        normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
        if _CCXT_SECRET_KEY_RE.match(normalized) and value is not None:
            mapping[key] = REDACTED
        elif isinstance(value, dict):
            _redact_sensitive(value)
    return mapping


def redacted_config(settings: Settings) -> dict[str, Any]:
    """Return a JSON-safe config dump with secrets replaced by ``REDACTED``."""
    data = settings.model_dump(mode="json")
    exchange = data.setdefault("exchange", {})
    for key in ("api_key", "api_secret", "private_key"):
        if exchange.get(key) is not None:
            exchange[key] = REDACTED
    if isinstance(exchange.get("ccxt_config"), dict):
        exchange["ccxt_config"] = _redact_sensitive(exchange["ccxt_config"])
    return data
