"""Exchange vs local reconciliation (Spec §6.3, §20)."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from system1.exchange.base import ExchangeAdapter, OrderInfo, PositionInfo


@dataclass
class Discrepancy:
    kind: str
    symbol: str
    detail: str
    local: dict[str, Any] = field(default_factory=dict)
    exchange: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "symbol": self.symbol,
            "detail": self.detail,
            "local": self.local,
            "exchange": self.exchange,
        }


@dataclass
class ReconciliationReport:
    checked_orders: int = 0
    checked_positions: int = 0
    discrepancies: list[Discrepancy] = field(default_factory=list)
    balance: dict[str, str] = field(default_factory=dict)

    @property
    def consistent(self) -> bool:
        return not self.discrepancies

    def as_dict(self) -> dict[str, Any]:
        return {
            "consistent": self.consistent,
            "checked_orders": self.checked_orders,
            "checked_positions": self.checked_positions,
            "discrepancies": [d.as_dict() for d in self.discrepancies],
        }


class Reconciler:
    def __init__(self, adapter: ExchangeAdapter) -> None:
        self.adapter = adapter

    async def reconcile(
        self,
        *,
        local_open_orders: list[Any],
        local_open_trades: list[Any],
        symbol: str | None = None,
    ) -> ReconciliationReport:
        report = ReconciliationReport()
        exchange_orders: list[OrderInfo] = await self.adapter.get_open_orders(symbol)
        exchange_positions: list[PositionInfo] = await self.adapter.get_positions(symbol)
        report.checked_orders = len(exchange_orders)
        report.checked_positions = len(exchange_positions)

        local_by_client = {o.client_order_id: o for o in local_open_orders}
        exchange_by_client = {o.client_order_id for o in exchange_orders if o.client_order_id}

        for client_id, order in local_by_client.items():
            if client_id not in exchange_by_client:
                report.discrepancies.append(
                    Discrepancy(
                        kind="order_missing_on_exchange",
                        symbol=order.symbol,
                        detail=f"local order {order.id} ({client_id}) not open on exchange",
                        local={"id": order.id, "client_order_id": client_id},
                    )
                )

        local_symbols = {t.symbol for t in local_open_trades}
        exchange_symbols = {p.symbol for p in exchange_positions}
        for position in exchange_positions:
            if position.symbol not in local_symbols:
                report.discrepancies.append(
                    Discrepancy(
                        kind="unexpected_exchange_position",
                        symbol=position.symbol,
                        detail="exchange has a position unknown locally",
                        exchange=position.as_dict(),
                    )
                )
        for trade in local_open_trades:
            if trade.symbol not in exchange_symbols:
                report.discrepancies.append(
                    Discrepancy(
                        kind="missing_exchange_position",
                        symbol=trade.symbol,
                        detail=f"local trade {trade.id} has no exchange-confirmed position",
                        local={"id": trade.id, "symbol": trade.symbol},
                    )
                )
        return report


__all__ = ["Discrepancy", "Reconciler", "ReconciliationReport"]
