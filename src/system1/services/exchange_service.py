"""Exchange service (Spec §6)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from system1.core.exceptions import ConfigurationError
from system1.core.settings import load_settings
from system1.exchange import (
    ExchangeAdapter,
    Reconciler,
    ReconciliationReport,
    build_adapter,
    build_ccxt_client,
)


class ExchangeService:
    def __init__(self) -> None:
        self._adapter: ExchangeAdapter | None = None

    async def connect(self, *, testnet: bool | None = None) -> None:
        settings = load_settings()
        # Default to the configured feed instead of silently forcing testnet.
        resolved_testnet = settings.exchange.testnet if testnet is None else testnet
        client = await build_ccxt_client(testnet=resolved_testnet)
        self._adapter = build_adapter(client)
        await self._adapter.connect()

    async def disconnect(self) -> None:
        if self._adapter:
            await self._adapter.disconnect()
            self._adapter = None

    @property
    def adapter(self) -> ExchangeAdapter:
        if self._adapter is None:
            raise ConfigurationError("exchange not connected; call connect() first")
        return self._adapter

    async def _ensure_connected(self) -> None:
        """Ensure the exchange is connected, connecting if necessary."""
        if self._adapter is None:
            settings = load_settings()
            client = await build_ccxt_client(testnet=settings.exchange.testnet)
            self._adapter = build_adapter(client)
            await self._adapter.connect()

    @staticmethod
    def _status_probe_symbol(exchange_name: str) -> str:
        # Bybit keeps a deep USDT-linear book; hyperliquid quotes perps in
        # USDC only, so probe with a symbol that exists on the target venue.
        return "BTC/USDC:USDC" if exchange_name.strip().lower() == "hyperliquid" else "BTC/USDT:USDT"

    async def status(self) -> dict[str, Any]:
        exchange_name = load_settings().exchange.name
        if self._adapter is None:
            return {"connected": False, "exchange": exchange_name}
        try:
            ticker = await self._adapter.get_ticker(self._status_probe_symbol(exchange_name))
            return {"connected": True, "exchange": exchange_name, "ticker": ticker}
        except Exception as exc:
            return {"connected": False, "exchange": exchange_name, "error": str(exc)}

    async def balance(self) -> list[dict[str, str]]:
        return [b.as_dict() for b in await self.adapter.get_balance()]

    async def markets(self, symbol: str | None = None) -> list[dict]:
        markets = await self.adapter.get_markets()
        if symbol:
            markets = [m for m in markets if m.symbol == symbol]
        return [m.as_dict() for m in markets]

    async def positions(self) -> list[dict]:
        return [p.as_dict() for p in await self.adapter.get_positions()]

    async def ticker(self, symbol: str) -> dict:
        return await self.adapter.get_ticker(symbol)

    async def reconcile(
        self,
        *,
        local_open_orders: list[Any],
        local_open_trades: list[Any],
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Reconcile local state with exchange (Spec §6.3, §20)."""
        reconciler = Reconciler(self.adapter)
        report = await reconciler.reconcile(
            local_open_orders=local_open_orders,
            local_open_trades=local_open_trades,
            symbol=symbol,
        )
        return report.as_dict()

    async def verify_exchange_stops(self, symbol: str) -> bool:
        """Verify reduce-only/stop coverage exists for the open position (Spec §7.3)."""
        positions = await self.adapter.get_positions(symbol)
        if not positions:
            return True
        open_orders = await self.adapter.get_open_orders(symbol)
        for pos in positions:
            covered = any(
                order.reduce_only
                or "stop" in (order.order_type or "").lower()
                or "stop" in str(order.raw.get("info", {})).lower()
                for order in open_orders
                if order.symbol == pos.symbol
            )
            if not covered:
                return False
        return True


__all__ = ["ExchangeService"]