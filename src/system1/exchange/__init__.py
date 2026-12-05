"""Exchange integration (Spec §6)."""
from system1.exchange.base import (
    BalanceEntry,
    ExchangeAdapter,
    MarketInfo,
    OrderInfo,
    PositionInfo,
)
from system1.exchange.bybit import BybitAdapter
from system1.exchange.ccxt_client import CCXTClient, build_ccxt_client, normalize_symbol
from system1.exchange.factory import ADAPTERS, build_adapter
from system1.exchange.hyperliquid import HyperliquidAdapter
from system1.exchange.errors import (
    ExchangeAuthenticationError,
    ExchangeConnectionError,
    ExchangeRateLimitError,
    ExchangeUnsupportedOperation,
    OrderRejectedError,
    map_ccxt_error,
)
from system1.exchange.reconciler import Discrepancy, Reconciler, ReconciliationReport
from system1.exchange.websocket import BybitWebSocketClient, StreamStats

__all__ = [
    "ADAPTERS",
    "BalanceEntry",
    "BybitAdapter",
    "BybitWebSocketClient",
    "CCXTClient",
    "Discrepancy",
    "ExchangeAdapter",
    "ExchangeAuthenticationError",
    "ExchangeConnectionError",
    "ExchangeRateLimitError",
    "HyperliquidAdapter",
    "ExchangeUnsupportedOperation",
    "MarketInfo",
    "OrderInfo",
    "OrderRejectedError",
    "PositionInfo",
    "Reconciler",
    "ReconciliationReport",
    "StreamStats",
    "build_adapter",
    "build_ccxt_client",
    "map_ccxt_error",
    "normalize_symbol",
]
