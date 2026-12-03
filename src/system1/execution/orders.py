"""Order lifecycle DTOs and state machine (Spec §7.1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any


class OrderLifecycleError(ValueError):
    pass


VALID_STATUSES = (
    "CREATED",
    "VALIDATED",
    "SUBMITTED",
    "ACKNOWLEDGED",
    "PARTIALLY_FILLED",
    "FILLED",
    "CANCELLED",
    "REJECTED",
    "EXPIRED",
    "FAILED",
)

TERMINAL_STATUSES = {
    "FILLED",
    "CANCELLED",
    "REJECTED",
    "EXPIRED",
    "FAILED",
}

VALID_TRANSITIONS: dict[str, set[str]] = {
    "CREATED": {"VALIDATED", "REJECTED", "FAILED"},
    "VALIDATED": {"SUBMITTED", "CANCELLED", "REJECTED", "FAILED"},
    "SUBMITTED": {"ACKNOWLEDGED", "REJECTED", "FAILED"},
    "ACKNOWLEDGED": {"PARTIALLY_FILLED", "FILLED", "CANCELLED", "REJECTED", "EXPIRED", "FAILED"},
    "PARTIALLY_FILLED": {"FILLED", "PARTIALLY_FILLED", "CANCELLED", "REJECTED", "EXPIRED", "FAILED"},
    "FILLED": set(),
    "CANCELLED": set(),
    "REJECTED": set(),
    "EXPIRED": set(),
    "FAILED": set(),
}


@dataclass
class Order:
    id: str
    client_order_id: str
    trade_id: str | None = None
    exchange: str = "bybit"
    exchange_order_id: str | None = None
    symbol: str = ""
    side: str = ""  # buy / sell
    order_type: str = "market"
    amount: Decimal = Decimal("0")
    price: Decimal | None = None
    filled: Decimal = Decimal("0")
    remaining: Decimal = Decimal("0")
    average_price: Decimal | None = None
    cost: Decimal = Decimal("0")
    fee: Decimal = Decimal("0")
    status: str = "CREATED"
    reduce_only: bool = False
    trading_mode: str = "paper"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: datetime | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation with decimal-safe strings."""
        return {
            "id": self.id,
            "client_order_id": self.client_order_id,
            "trade_id": self.trade_id,
            "exchange": self.exchange,
            "exchange_order_id": self.exchange_order_id,
            "symbol": self.symbol,
            "side": self.side,
            "order_type": self.order_type,
            "amount": str(self.amount),
            "price": str(self.price) if self.price is not None else None,
            "filled": str(self.filled),
            "remaining": str(self.remaining),
            "average_price": str(self.average_price) if self.average_price is not None else None,
            "cost": str(self.cost),
            "fee": str(self.fee),
            "status": self.status,
            "reduce_only": self.reduce_only,
            "trading_mode": self.trading_mode,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
        }

    def transition(self, new_status: str) -> None:
        if new_status not in VALID_TRANSITIONS.get(self.status, set()):
            raise OrderLifecycleError(
                f"invalid transition {self.status} -> {new_status}"
            )
        self.status = new_status
        self.updated_at = datetime.now(timezone.utc)
        if new_status == "FILLED" and self.filled_at is None:
            self.filled_at = self.updated_at

    def apply_fill(self, fill_qty: Decimal, fill_price: Decimal, fill_fee: Decimal = Decimal("0")) -> None:
        if self.remaining < fill_qty:
            raise OrderLifecycleError(f"fill {fill_qty} exceeds remaining {self.remaining}")
        prev_filled = self.filled
        self.filled += fill_qty
        self.remaining = self.amount - self.filled
        if self.average_price is None:
            self.average_price = fill_price
        else:
            self.average_price = (
                self.average_price * prev_filled + fill_price * fill_qty
            ) / self.filled
        self.cost = self.average_price * self.filled
        self.fee += fill_fee
        if self.remaining == 0:
            self.transition("FILLED")
        else:
            self.transition("PARTIALLY_FILLED")


@dataclass
class Trade:
    id: str
    exchange: str
    symbol: str
    side: str  # long / short
    is_open: bool = True
    entry_price: Decimal = Decimal("0")
    exit_price: Decimal | None = None
    quantity: Decimal = Decimal("0")
    stake_amount: Decimal = Decimal("0")
    leverage: Decimal = Decimal("1")
    timeframe: str = "15m"
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    realized_profit: Decimal = Decimal("0")
    unrealized_profit: Decimal = Decimal("0")
    fees: Decimal = Decimal("0")
    funding_fees: Decimal = Decimal("0")
    exit_reason: str | None = None
    trading_mode: str = "paper"
    orders: list[Order] = field(default_factory=list)


@dataclass
class OrderInstruction:
    trade_id: str | None
    symbol: str
    side: str  # buy / sell
    order_type: str
    amount: Decimal
    price: Decimal | None = None
    reduce_only: bool = False
    client_order_id: str | None = None
    idempotency_key: str | None = None


__all__ = [
    "Order",
    "OrderInstruction",
    "OrderLifecycleError",
    "Trade",
    "VALID_STATUSES",
    "VALID_TRANSITIONS",
]