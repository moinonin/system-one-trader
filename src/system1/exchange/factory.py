"""Adapter selection by configured exchange (Spec §6)."""
from __future__ import annotations

from system1.core.exceptions import ConfigurationError
from system1.exchange.base import ExchangeAdapter
from system1.exchange.bybit import BybitAdapter
from system1.exchange.ccxt_client import CCXTClient
from system1.exchange.hyperliquid import HyperliquidAdapter

# Both adapters share the BybitAdapter constructor (a CCXTClient).
ADAPTERS: dict[str, type[BybitAdapter]] = {
    "bybit": BybitAdapter,
    "hyperliquid": HyperliquidAdapter,
}


def build_adapter(client: CCXTClient) -> ExchangeAdapter:
    """Build the platform adapter for ``client``'s configured exchange."""
    name = (client.exchange_name or "").strip().lower()
    adapter_cls = ADAPTERS.get(name)
    if adapter_cls is None:
        raise ConfigurationError(
            f"no exchange adapter for {client.exchange_name!r} "
            f"(supported: {', '.join(sorted(ADAPTERS))})"
        )
    return adapter_cls(client)


__all__ = ["ADAPTERS", "build_adapter"]
