"""Hyperliquid adapter over CCXT REST (Spec §6)."""
from __future__ import annotations

from system1.exchange.bybit import BybitAdapter


class HyperliquidAdapter(BybitAdapter):
    """Adapter over the ccxt ``hyperliquid`` class.

    The unified method surface (markets, tickers, OHLCV, orders, positions) is
    exchange-agnostic CCXT code shared with :class:`BybitAdapter`. What differs
    is the credential model, handled upstream in :class:`CCXTClient`:

    - signing uses ``walletAddress`` + ``privateKey`` (an EVM wallet; the
      ``apiKey``/``secret`` pair is ignored by ccxt's hyperliquid class);
    - vault trading routes through ``ccxt_config.options.vaultAddress``
      (``"HL:<id>"``) or the wallet of the API/agent wallet itself.
    """

    name = "hyperliquid"


__all__ = ["HyperliquidAdapter"]
