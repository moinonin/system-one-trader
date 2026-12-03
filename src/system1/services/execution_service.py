"""Execution service (Spec §7). Persists paper orders to SQLite."""
from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any

from system1.core.settings import load_settings
from system1.execution import OrderInstruction
from system1.execution.paper_broker import PaperBroker
from system1.persistence.database import build_database
from system1.persistence.repositories.order_repository import OrderRepository


def _order_dict(record) -> dict[str, Any]:
    """Serialise a persisted Order (the SQLAlchemy model has no ``as_dict``)."""
    return {
        "id": record.id,
        "exchange": record.exchange,
        "exchange_order_id": record.exchange_order_id,
        "client_order_id": record.client_order_id,
        "trade_id": record.trade_id,
        "symbol": record.symbol,
        "side": record.side,
        "order_type": record.order_type,
        "price": str(record.price) if record.price is not None else None,
        "average_price": str(record.average_price)
        if record.average_price is not None
        else None,
        "amount": str(record.amount),
        "filled": str(record.filled),
        "remaining": str(record.remaining),
        "cost": str(record.cost),
        "fee": str(record.fee),
        "status": record.status,
        "reduce_only": record.reduce_only,
        "trading_mode": record.trading_mode,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "updated_at": record.updated_at.isoformat() if record.updated_at else None,
        "filled_at": record.filled_at.isoformat() if record.filled_at else None,
    }


class ExecutionService:
    def __init__(self) -> None:
        settings = load_settings()
        self.settings = settings
        self.paper_broker = PaperBroker(
            starting_balance=Decimal(str(settings.paper.starting_balance)),
            taker_fee=Decimal(str(settings.paper.taker_fee)),
            slippage_bps=Decimal(str(settings.paper.slippage_bps)),
        )
        self.database = build_database()
        self.database.create_all()

    async def _resolve_price(
        self, symbol: str, price: Decimal | str | float | None
    ) -> Decimal:
        if price is not None:
            return Decimal(str(price))
        # Imported lazily to avoid a services-package import cycle.
        from system1.services.exchange_service import ExchangeService

        exchange = ExchangeService()
        await exchange.connect(testnet=self.settings.exchange.testnet)
        try:
            ticker = await exchange.ticker(symbol)
        finally:
            await exchange.disconnect()
        last = ticker.get("last") or ticker.get("close")
        if last is None:
            raise ValueError(f"no ticker price available for {symbol}")
        return Decimal(str(last))

    async def submit(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str,
        amount: Decimal | str | float,
        price: Decimal | str | float | None = None,
        mark_price: Decimal | str | float | None = None,
        reduce_only: bool = False,
        trade_id: str | None = None,
    ) -> dict:
        reference = mark_price
        if reference is None and order_type == "market":
            reference = price
        mark_price_resolved = await self._resolve_price(symbol, reference)
        client_order_id = f"s1-{uuid.uuid4().hex}"
        instruction = OrderInstruction(
            trade_id=trade_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            amount=Decimal(str(amount)),
            price=Decimal(str(price)) if price is not None else None,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
            idempotency_key=f"paper-{uuid.uuid4().hex}",
        )
        order = await self.paper_broker.submit(instruction, mark_price_resolved)
        with self.database.session() as session:
            repository = OrderRepository(session)
            record = repository.create(
                exchange=self.settings.exchange.name,
                symbol=symbol,
                side=side,
                order_type=order_type,
                amount=Decimal(str(amount)),
                price=Decimal(str(price)) if price is not None else None,
                trade_id=trade_id,
                reduce_only=reduce_only,
                client_order_id=client_order_id,
                trading_mode="paper",
                status="CREATED",
            )
            repository.apply_exchange_state(
                record,
                status=order.status,
                filled=order.filled,
                average_price=order.average_price,
                exchange_order_id=order.id,
            )
            record.fee = order.fee
            repository.record_event(
                record,
                event_type="submitted",
                exchange_event_id=f"{order.id}:{order.status}",
                payload=order.as_dict(),
            )
            return _order_dict(record)

    async def cancel(self, order_id: str) -> bool:
        with self.database.session() as session:
            repository = OrderRepository(session)
            record = repository.get(order_id)
            if record is None:
                record = session.query(OrderRepository.model).filter_by(
                    exchange_order_id=order_id
                ).one_or_none()
            if record is None or record.status in {
                "FILLED",
                "CANCELLED",
                "REJECTED",
                "EXPIRED",
                "FAILED",
            }:
                return False
            await self.paper_broker.cancel(record.exchange_order_id or record.id)
            repository.apply_exchange_state(record, status="CANCELLED")
            repository.record_event(
                record,
                event_type="cancelled",
                exchange_event_id=f"{record.id}:CANCELLED",
                payload={"reason": "operator_cancel"},
            )
            return True

    def status(self, order_id: str | None = None) -> dict:
        with self.database.session() as session:
            repository = OrderRepository(session)
            if order_id is not None:
                record = repository.get(order_id)
                if record is None:
                    record = session.query(OrderRepository.model).filter_by(
                        exchange_order_id=order_id
                    ).one_or_none()
                if record is None:
                    return {"error": f"order {order_id} not found"}
                return _order_dict(record)
            return {
                "mode": "paper",
                "open_orders": len(repository.open_orders()),
            }

    def list(
        self, *, symbol: str | None = None, status: str | None = None, limit: int = 50
    ) -> dict:
        with self.database.session() as session:
            repository = OrderRepository(session)
            records = repository.list_orders(status=status, limit=limit)
            if symbol:
                records = [r for r in records if r.symbol == symbol]
            orders = [_order_dict(record) for record in records]
        return {"orders": orders, "count": len(orders)}


__all__ = ["ExecutionService"]
