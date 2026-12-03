"""Paper broker lifecycle and decimal accounting tests."""
from __future__ import annotations

from decimal import Decimal

import pytest

from system1.execution.orders import OrderInstruction
from system1.execution.paper_broker import PaperBroker


@pytest.mark.asyncio
async def test_market_order_has_valid_fill_and_average_price() -> None:
    broker = PaperBroker(slippage_bps=Decimal("2"), taker_fee=Decimal("0.00055"))
    order = await broker.submit(
        OrderInstruction(
            trade_id=None,
            symbol="BTC/USDT:USDT",
            side="buy",
            order_type="market",
            amount=Decimal("0.01"),
        ),
        Decimal("50000"),
    )
    assert order.status == "FILLED"
    assert order.filled == Decimal("0.01")
    assert order.remaining == Decimal("0")
    assert order.average_price == Decimal("50010.0000")
    assert order.fee == Decimal("0.27505500000")
    assert order.filled_at is not None


@pytest.mark.asyncio
async def test_open_limit_order_can_be_cancelled() -> None:
    broker = PaperBroker()
    order = await broker.submit(
        OrderInstruction(
            trade_id=None,
            symbol="BTC/USDT:USDT",
            side="buy",
            order_type="limit",
            amount=Decimal("0.01"),
            price=Decimal("40000"),
        ),
        Decimal("50000"),
    )
    assert order.status == "ACKNOWLEDGED"
    assert broker.open_orders[order.id] is order
    assert await broker.cancel(order.id) is True
    assert order.status == "CANCELLED"
    assert order.id not in broker.open_orders
    assert await broker.cancel(order.id) is False
