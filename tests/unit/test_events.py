"""Event bus behaviour tests."""
from __future__ import annotations

import asyncio

import pytest

from system1.core.events import Event, EventBus


@pytest.mark.asyncio
async def test_publish_delivers_to_subscriber() -> None:
    bus = EventBus()
    queue = bus.subscribe("candle_closed")
    await bus.publish(Event(name="candle_closed", payload={"symbol": "BTC/USDT:USDT"}))
    received = queue.get_nowait()
    assert received.name == "candle_closed"
    assert received.payload["symbol"] == "BTC/USDT:USDT"


@pytest.mark.asyncio
async def test_drain_stops_delivery_and_empties_queues() -> None:
    bus = EventBus()
    queue = bus.subscribe("order_filled")
    await bus.publish(Event(name="order_filled"))
    await bus.drain()
    assert bus.closed is True
    assert queue.empty()
    with pytest.raises(RuntimeError):
        await bus.publish(Event(name="order_filled"))


@pytest.mark.asyncio
async def test_subscribers_are_isolated_by_event_name() -> None:
    bus = EventBus()
    candles = bus.subscribe("candle_closed")
    orders = bus.subscribe("order_filled")
    await bus.publish(Event(name="candle_closed"))
    assert not candles.empty()
    assert orders.empty()
