"""Exchange adapter interface (Spec §6.4). Every method is async."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass
class MarketInfo:
    symbol: str
    base: str | None = None
    quote: str | None = None
    contract_type: str | None = None
    active: bool = True
    price_precision: int | None = None
    amount_precision: int | None = None
    min_notional: Decimal | None = None
    maker_fee: Decimal | None = None
    taker_fee: Decimal | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "base": self.base,
            "quote": self.quote,
            "contract_type": self.contract_type,
            "active": self.active,
            "price_precision": self.price_precision,
            "amount_precision": self.amount_precision,
            "min_notional": str(self.min_notional) if self.min_notional is not None else None,
            "maker_fee": str(self.maker_fee) if self.maker_fee is not None else None,
            "taker_fee": str(self.taker_fee) if self.taker_fee is not None else None,
        }


@dataclass
class BalanceEntry:
    asset: str
    total: Decimal
    free: Decimal
    used: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "asset": self.asset,
            "total": str(self.total),
            "free": str(self.free),
            "used": str(self.used),
        }


@dataclass
class PositionInfo:
    symbol: str
    side: str
    quantity: Decimal
    entry_price: Decimal
    mark_price: Decimal | None = None
    unrealized_pnl: Decimal | None = None
    leverage: Decimal | None = None
    liquidation_price: Decimal | None = None
    exchange_position_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "quantity": str(self.quantity),
            "entry_price": str(self.entry_price),
            "mark_price": str(self.mark_price) if self.mark_price is not None else None,
            "unrealized_pnl": str(self.unrealized_pnl) if self.unrealized_pnl is not None else None,
            "leverage": str(self.leverage) if self.leverage is not None else None,
            "liquidation_price": str(self.liquidation_price)
            if self.liquidation_price is not None
            else None,
            "exchange_position_id": self.exchange_position_id,
            "extra": self.extra,
        }


@dataclass
class OrderInfo:
    id: str
    symbol: str
    side: str
    order_type: str
    amount: Decimal
    price: Decimal | None = None
    filled: Decimal = Decimal("0")
    remaining: Decimal | None = None
    average_price: Decimal | None = None
    status: str = "submitted"
    client_order_id: str | None = None
    reduce_only: bool = False
    fee: Decimal = Decimal("0")
    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "symbol": self.symbol,
            "side": self.side,
            "order_type": self.order_type,
            "amount": str(self.amount),
            "price": str(self.price) if self.price is not None else None,
            "filled": str(self.filled),
            "remaining": str(self.remaining) if self.remaining is not None else None,
            "average_price": str(self.average_price) if self.average_price is not None else None,
            "status": self.status,
            "client_order_id": self.client_order_id,
            "reduce_only": self.reduce_only,
            "fee": str(self.fee),
        }


class ExchangeAdapter(ABC):
    name: str = "exchange"

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def disconnect(self) -> None: ...

    @abstractmethod
    async def get_markets(self) -> list[MarketInfo]: ...

    @abstractmethod
    async def get_balance(self) -> list[BalanceEntry]: ...

    @abstractmethod
    async def get_positions(self, symbol: str | None = None) -> list[PositionInfo]: ...

    @abstractmethod
    async def get_ticker(self, symbol: str) -> dict[str, Any]: ...

    @abstractmethod
    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]: ...

    @abstractmethod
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
    ) -> OrderInfo: ...

    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str | None = None) -> bool: ...

    @abstractmethod
    async def get_order(self, order_id: str, symbol: str | None = None) -> OrderInfo: ...

    @abstractmethod
    async def get_open_orders(self, symbol: str | None = None) -> list[OrderInfo]: ...

    @abstractmethod
    async def get_my_trades(self, symbol: str | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    async def close_position(
        self, symbol: str, quantity: Decimal | None = None
    ) -> OrderInfo: ...

    @abstractmethod
    async def set_leverage(self, symbol: str, leverage: Decimal) -> bool: ...
