"""Async CCXT client wrapper (Spec §6.1, §6.4)."""
from __future__ import annotations

import asyncio
import random
import re
from typing import Any

from system1.core.exceptions import ConfigurationError
from system1.exchange.errors import ExchangeConnectionError, map_ccxt_error


def normalize_symbol(symbol: str, market_type: str = "linear") -> str:
    """Normalise ``BTCUSDT``/``BTC/USDT`` to CCXT unified ``BTC/USDT:USDT``."""
    s = symbol.strip().upper()
    if ":" in s:
        return s
    if "/" not in s:
        for quote in ("USDT", "USDC", "USD", "BTC", "ETH"):
            if s.endswith(quote) and len(s) > len(quote):
                base = s[: -len(quote)]
                return f"{base}/{quote}:{quote}" if market_type == "linear" else f"{base}/{quote}"
        return s
    if market_type == "linear":
        base, quote = s.split("/", 1)
        quote = quote.split(":")[0]
        return f"{base}/{quote}:{quote}"
    return s


def exchange_market_id(symbol: str) -> str:
    return symbol.replace("/", "").split(":")[0]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into ``base`` (nested dicts merged, values win)."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _strip_none(mapping: dict[str, Any]) -> dict[str, Any]:
    """Drop null values (YAML empty keys, e.g. an all-commented ``options:``).

    A bare ``options:`` in YAML parses as ``None``; passing it through would
    replace the client's built-in options dict and crash ccxt.
    """
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        if value is None:
            continue
        out[key] = _strip_none(value) if isinstance(value, dict) else value
    return out


_HEX_ADDRESS_RE = re.compile(r"^(0x)?[0-9a-fA-F]{40}$")


def _hyperliquid_vault_address(ccxt_config: dict[str, Any]) -> str | None:
    """Normalise ``options.vaultAddress`` to the hex form ccxt can sign with.

    ccxt folds ``options.vaultAddress`` into the signed action hash as raw
    hex, so it must be the vault's EVM address. The Hyperliquid UI displays
    vault addresses as ``HL:0x...`` — that prefix is stripped here. A value
    that is not a hex address (e.g. a vault NAME) would crash the first
    signed call with a base-16 decoding error, so it is rejected up front.
    """
    options = ccxt_config.get("options")
    vault = options.get("vaultAddress") if isinstance(options, dict) else None
    if not vault:
        return None
    cleaned = str(vault).strip()
    if cleaned[:3].upper() == "HL:":
        cleaned = cleaned[3:].strip()
    if not _HEX_ADDRESS_RE.match(cleaned):
        raise ConfigurationError(
            f"exchange.ccxt_config.options.vaultAddress {vault!r} is not an EVM "
            "address: use the vault's 0x-address (vault NAMES are not supported "
            "by the installed ccxt)"
        )
    return cleaned


def _normalized_ccxt_config(exchange_name: str, ccxt_config: dict[str, Any]) -> dict[str, Any]:
    """User passthrough with nulls dropped and hyperliquid vault normalised."""
    cfg = _strip_none(ccxt_config)
    if exchange_name.strip().lower() == "hyperliquid":
        vault = _hyperliquid_vault_address(cfg)
        if vault is not None:
            options = dict(cfg.get("options") or {})
            options["vaultAddress"] = vault
            cfg = {**cfg, "options": options}
    return cfg


class CCXTClient:
    def __init__(
        self,
        *,
        exchange_name: str = "bybit",
        market_type: str = "linear",
        api_key: str | None = None,
        api_secret: str | None = None,
        wallet_address: str | None = None,
        private_key: str | None = None,
        ccxt_config: dict[str, Any] | None = None,
        testnet: bool = True,
        timeout_ms: int = 20_000,
        max_retries: int = 3,
    ) -> None:
        self.exchange_name = exchange_name
        self.market_type = market_type
        self.api_key = api_key
        self.api_secret = api_secret
        # Hyperliquid-style credentials (ccxt signs with the EVM wallet).
        self.wallet_address = wallet_address
        self.private_key = private_key
        # User passthrough (e.g. options.vaultAddress, rateLimit); merged over
        # the built-in config in exchange_config().
        self.ccxt_config = dict(ccxt_config) if ccxt_config else {}
        self.testnet = testnet
        self.timeout_ms = timeout_ms
        self.max_retries = max_retries
        self._exchange: Any = None

    def exchange_config(self) -> dict[str, Any]:
        """Constructor config for the ccxt exchange class.

        Built-in defaults, then wallet credentials, then the user's
        ``ccxt_config`` deep-merged on top (its values win).
        """
        config: dict[str, Any] = {
            "apiKey": self.api_key or "",
            "secret": self.api_secret or "",
            "enableRateLimit": True,
            "timeout": self.timeout_ms,
            "options": {"defaultType": self.market_type, "adjustForTimeDifference": True},
        }
        if self.wallet_address:
            config["walletAddress"] = self.wallet_address
        if self.private_key:
            config["privateKey"] = self.private_key
        return _deep_merge(
            config, _normalized_ccxt_config(self.exchange_name, self.ccxt_config)
        )

    @property
    def connected(self) -> bool:
        return self._exchange is not None

    async def connect(self) -> None:
        if self._exchange is not None:
            return
        try:
            import ccxt.async_support as ccxt_async
        except ImportError as exc:  # pragma: no cover - dependency present in install
            raise ConfigurationError("ccxt is not installed; run pip install ccxt") from exc
        if not hasattr(ccxt_async, self.exchange_name):
            raise ConfigurationError(f"unsupported exchange {self.exchange_name!r}")
        cls = getattr(ccxt_async, self.exchange_name)
        self._exchange = cls(self.exchange_config())
        if self.testnet and hasattr(self._exchange, "set_sandbox_mode"):
            self._exchange.set_sandbox_mode(True)
        try:
            await self._exchange.load_markets()
        except Exception as exc:  # map to platform exception
            await self.disconnect()
            raise map_ccxt_error(exc) from exc

    async def disconnect(self) -> None:
        if self._exchange is not None:
            try:
                await self._exchange.close()
            finally:
                self._exchange = None

    async def _call(self, method: str, *args: Any, retry: bool = True, **kwargs: Any) -> Any:
        if self._exchange is None:
            await self.connect()
        attempts = self.max_retries if retry else 1
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return await getattr(self._exchange, method)(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt == attempts:
                    break
                delay = min(8.0, 0.25 * (2 ** (attempt - 1))) + random.uniform(0, 0.1)
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise map_ccxt_error(last_exc) from last_exc

    async def load_markets(self, reload: bool = False) -> dict[str, Any]:
        if self._exchange is None:
            await self.connect()
        try:
            return await self._exchange.load_markets(reload)
        except Exception as exc:
            raise map_ccxt_error(exc) from exc

    async def fetch_markets(self) -> list[dict[str, Any]]:
        return list(await self._call("fetch_markets"))

    async def fetch_balance(self) -> dict[str, Any]:
        return await self._call("fetch_balance")

    async def fetch_positions(self, symbols: list[str] | None = None) -> list[dict[str, Any]]:
        try:
            return list(await self._call("fetch_positions", symbols))
        except Exception as exc:
            if type(exc).__name__ == "NotSupported":
                raise map_ccxt_error(exc) from exc
            raise

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        return await self._call("fetch_ticker", normalize_symbol(symbol, self.market_type))

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]:
        rows = await self._call(
            "fetch_ohlcv", normalize_symbol(symbol, self.market_type), timeframe, since, limit
        )
        return [[float(v) for v in row[:6]] for row in rows]

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "15m",
        since: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]:
        """Alias used by :class:`HistoricalDownloader` (``OHLCVSource`` protocol)."""
        return await self.fetch_ohlcv(symbol, timeframe, since, limit)

    async def create_order(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str,
        amount: float,
        price: float | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Never retry order creation: a timeout can mean the exchange accepted
        # the order, so a retry may duplicate a live position.
        return await self._call(
            "create_order",
            normalize_symbol(symbol, self.market_type),
            order_type,
            side,
            amount,
            price,
            params or {},
            retry=False,
        )

    async def cancel_order(
        self, order_id: str, symbol: str | None = None
    ) -> dict[str, Any]:
        return await self._call(
            "cancel_order", order_id, normalize_symbol(symbol, self.market_type) if symbol else None
        )

    async def fetch_order(self, order_id: str, symbol: str | None = None) -> dict[str, Any]:
        return await self._call(
            "fetch_order", order_id, normalize_symbol(symbol, self.market_type) if symbol else None
        )

    async def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return list(
            await self._call(
                "fetch_open_orders",
                normalize_symbol(symbol, self.market_type) if symbol else None,
            )
        )

    async def fetch_my_trades(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return list(
            await self._call(
                "fetch_my_trades",
                normalize_symbol(symbol, self.market_type) if symbol else None,
            )
        )

    async def set_leverage(self, leverage: float, symbol: str) -> dict[str, Any]:
        return await self._call(
            "set_leverage", leverage, normalize_symbol(symbol, self.market_type)
        )

    async def close(self) -> None:
        await self.disconnect()


async def build_ccxt_client(**overrides: Any) -> CCXTClient:
    from system1.core.settings import load_settings

    settings = load_settings()
    api_key = settings.exchange.api_key.get_secret_value() if settings.exchange.api_key else None
    api_secret = (
        settings.exchange.api_secret.get_secret_value()
        if settings.exchange.api_secret
        else None
    )
    wallet_address = (
        settings.exchange.wallet_address.get_secret_value()
        if settings.exchange.wallet_address
        else None
    )
    private_key = (
        settings.exchange.private_key.get_secret_value() if settings.exchange.private_key else None
    )
    values = {
        "exchange_name": settings.exchange.name,
        "market_type": settings.exchange.market_type,
        "api_key": api_key,
        "api_secret": api_secret,
        "wallet_address": wallet_address,
        "private_key": private_key,
        "ccxt_config": dict(settings.exchange.ccxt_config),
        "testnet": settings.exchange.testnet,
    }
    values.update(overrides)
    return CCXTClient(**values)


__all__ = ["CCXTClient", "build_ccxt_client", "exchange_market_id", "normalize_symbol"]
