"""Bybit adapter over CCXT REST (Spec §6)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from system1.exchange.base import (
    BalanceEntry,
    ExchangeAdapter,
    MarketInfo,
    OrderInfo,
    PositionInfo,
)
from system1.exchange.ccxt_client import CCXTClient
from system1.exchange.errors import ExchangeUnsupportedOperation, OrderRejectedError


def _d(value: Any, default: str = "0") -> Decimal:
    if value is None or value == "":
        return Decimal(default)
    return Decimal(str(value))


def _map_status(status: str | None) -> str:
    mapping = {
        "open": "SUBMITTED",
        "new": "ACKNOWLEDGED",
        "partially_filled": "PARTIALLY_FILLED",
        "closed": "FILLED",
        "canceled": "CANCELLED",
        "cancelled": "CANCELLED",
        "rejected": "REJECTED",
        "expired": "EXPIRED",
    }
    return mapping.get((status or "").lower(), "SUBMITTED")


def _precision_digits(value: Any) -> int | None:
    """Normalise CCXT precision (step size or digit count) to decimal places."""
    if value is None:
        return None
    try:
        step = Decimal(str(value))
    except (TypeError, ValueError, ArithmeticError):
        return None
    if step <= 0:
        return None
    if step == step.to_integral_value():
        return 0
    exponent = -step.normalize().as_tuple().exponent
    return max(0, int(exponent))


class BybitAdapter(ExchangeAdapter):
    name = "bybit"

    def __init__(self, client: CCXTClient) -> None:
        self.client = client
        self.testnet = client.testnet

    async def connect(self) -> None:
        await self.client.connect()

    async def disconnect(self) -> None:
        await self.client.disconnect()

    async def get_markets(self) -> list[MarketInfo]:
        markets = await self.client.fetch_markets()
        out: list[MarketInfo] = []
        for market in markets:
            precision = market.get("precision") or {}
            limits = (market.get("limits") or {}).get("cost") or {}
            out.append(
                MarketInfo(
                    symbol=market.get("symbol", ""),
                    base=market.get("base"),
                    quote=market.get("quote"),
                    contract_type=market.get("type") or market.get("contract"),
                    active=bool(market.get("active", True)),
                    price_precision=_precision_digits(precision.get("price")),
                    amount_precision=_precision_digits(precision.get("amount")),
                    min_notional=_d(limits.get("min")) if limits.get("min") else None,
                    maker_fee=_d(market.get("maker")) if market.get("maker") is not None else None,
                    taker_fee=_d(market.get("taker")) if market.get("taker") is not None else None,
                )
            )
        return out

    async def get_balance(self) -> list[BalanceEntry]:
        balance = await self.client.fetch_balance()
        total = balance.get("total") or {}
        free = balance.get("free") or {}
        used = balance.get("used") or {}
        out: list[BalanceEntry] = []
        for asset, amount in total.items():
            entry = BalanceEntry(
                asset=asset,
                total=_d(amount),
                free=_d(free.get(asset, 0)),
                used=_d(used.get(asset, 0)),
            )
            if entry.total != 0 or entry.free != 0 or entry.used != 0:
                out.append(entry)
        return sorted(out, key=lambda e: e.asset)

    async def get_positions(self, symbol: str | None = None) -> list[PositionInfo]:
        raw = await self.client.fetch_positions([symbol] if symbol else None)
        out: list[PositionInfo] = []
        for pos in raw:
            quantity = _d(pos.get("contracts") or pos.get("info", {}).get("size"))
            if quantity == 0:
                continue
            out.append(
                PositionInfo(
                    symbol=pos.get("symbol", symbol or ""),
                    side=(pos.get("side") or "long").upper(),
                    quantity=quantity,
                    entry_price=_d(pos.get("entryPrice")),
                    mark_price=_d(pos.get("markPrice")) if pos.get("markPrice") else None,
                    unrealized_pnl=_d(pos.get("unrealizedPnl"))
                    if pos.get("unrealizedPnl") is not None
                    else None,
                    leverage=_d(pos.get("leverage")) if pos.get("leverage") else None,
                    liquidation_price=_d(pos.get("liquidationPrice"))
                    if pos.get("liquidationPrice")
                    else None,
                    exchange_position_id=str(pos.get("id")) if pos.get("id") else None,
                    extra={"info": pos.get("info", {})},
                )
            )
        return out

    async def get_ticker(self, symbol: str) -> dict[str, Any]:
        ticker = await self.client.fetch_ticker(symbol)
        return {
            "symbol": ticker.get("symbol", symbol),
            "last": ticker.get("last"),
            "bid": ticker.get("bid"),
            "ask": ticker.get("ask"),
            "percentage": ticker.get("percentage"),
            "base_volume": ticker.get("baseVolume"),
            "quote_volume": ticker.get("quoteVolume"),
            "timestamp": ticker.get("timestamp"),
        }

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]:
        return await self.client.fetch_ohlcv(symbol, timeframe, since, limit)

    @staticmethod
    def _order_from_raw(raw: dict[str, Any]) -> OrderInfo:
        return OrderInfo(
            id=str(raw.get("id", "")),
            symbol=raw.get("symbol", ""),
            side=(raw.get("side") or "").upper(),
            order_type=raw.get("type") or "market",
            amount=_d(raw.get("amount")),
            price=_d(raw.get("price")) if raw.get("price") else None,
            filled=_d(raw.get("filled")),
            remaining=_d(raw.get("remaining")) if raw.get("remaining") is not None else None,
            average_price=_d(raw.get("average")) if raw.get("average") else None,
            status=_map_status(raw.get("status")),
            client_order_id=raw.get("clientOrderId"),
            reduce_only=bool(raw.get("reduceOnly", False)),
            fee=_d((raw.get("fee") or {}).get("cost")),
            raw=raw,
        )

    async def create_order(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str,
        amount: Decimal,
        price: Decimal | None = None,
        reduce_only: bool = False,
        client_order_id: str | None = None,
    ) -> OrderInfo:
        params: dict[str, Any] = {"reduceOnly": reduce_only}
        if client_order_id:
            params["orderLinkId"] = client_order_id
        try:
            raw = await self.client.create_order(
                symbol=symbol,
                side=side.lower(),
                order_type=order_type.lower(),
                amount=float(amount),
                price=float(price) if price is not None else None,
                params=params,
            )
        except Exception as exc:
            raise OrderRejectedError(str(exc)) from exc
        return self._order_from_raw(raw)

    async def cancel_order(self, order_id: str, symbol: str | None = None) -> bool:
        await self.client.cancel_order(order_id, symbol)
        return True

    async def get_order(self, order_id: str, symbol: str | None = None) -> OrderInfo:
        return self._order_from_raw(await self.client.fetch_order(order_id, symbol))

    async def get_open_orders(self, symbol: str | None = None) -> list[OrderInfo]:
        return [self._order_from_raw(raw) for raw in await self.client.fetch_open_orders(symbol)]

    async def get_my_trades(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return await self.client.fetch_my_trades(symbol)

    async def close_position(self, symbol: str, quantity: Decimal | None = None) -> OrderInfo:
        positions = await self.get_positions(symbol)
        if not positions:
            raise ExchangeUnsupportedOperation(f"no open exchange position for {symbol}")
        position = positions[0]
        qty = quantity or position.quantity
        side = "sell" if position.side == "LONG" else "buy"
        return await self.create_order(
            symbol=symbol,
            side=side,
            order_type="market",
            amount=qty,
            reduce_only=True,
        )

    async def set_leverage(self, symbol: str, leverage: Decimal) -> bool:
        await self.client.set_leverage(float(leverage), symbol)
        return True


__all__ = ["BybitAdapter"]
