"""Event primitives and concrete platform events (Spec §2.3, §4, §7)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, ClassVar, Literal

Lane = Literal["market", "execution", "system"]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Event:
    name: str
    payload: dict[str, Any] = field(default_factory=dict)
    occurred_at: str = field(default_factory=_utc_iso)
    lane: ClassVar[Lane] = "system"


# --- Market data events ---------------------------------------------------
@dataclass(frozen=True)
class CandleClosed(Event):
    name: str = "candle_closed"
    lane: ClassVar[Lane] = "market"
    symbol: str = ""
    timeframe: str = ""
    timestamp: int = 0


@dataclass(frozen=True)
class TickerUpdated(Event):
    name: str = "ticker_updated"
    lane: ClassVar[Lane] = "market"
    symbol: str = ""
    last: float = 0.0


@dataclass(frozen=True)
class TradeReceived(Event):
    name: str = "trade_received"
    lane: ClassVar[Lane] = "market"
    symbol: str = ""
    price: float = 0.0
    quantity: float = 0.0


@dataclass(frozen=True)
class OrderBookUpdated(Event):
    name: str = "order_book_updated"
    lane: ClassVar[Lane] = "market"
    symbol: str = ""


# --- Execution events -----------------------------------------------------
@dataclass(frozen=True)
class OrderSubmitted(Event):
    name: str = "order_submitted"
    lane: ClassVar[Lane] = "execution"
    order_id: str = ""


@dataclass(frozen=True)
class OrderAcknowledged(Event):
    name: str = "order_acknowledged"
    lane: ClassVar[Lane] = "execution"
    order_id: str = ""


@dataclass(frozen=True)
class OrderPartiallyFilled(Event):
    name: str = "order_partially_filled"
    lane: ClassVar[Lane] = "execution"
    order_id: str = ""
    filled: Decimal = Decimal("0")


@dataclass(frozen=True)
class OrderFilled(Event):
    name: str = "order_filled"
    lane: ClassVar[Lane] = "execution"
    order_id: str = ""


@dataclass(frozen=True)
class OrderCancelled(Event):
    name: str = "order_cancelled"
    lane: ClassVar[Lane] = "execution"
    order_id: str = ""


@dataclass(frozen=True)
class OrderRejected(Event):
    name: str = "order_rejected"
    lane: ClassVar[Lane] = "execution"
    order_id: str = ""
    reason: str = ""


@dataclass(frozen=True)
class PositionOpened(Event):
    name: str = "position_opened"
    lane: ClassVar[Lane] = "execution"
    trade_id: str = ""


@dataclass(frozen=True)
class PositionUpdated(Event):
    name: str = "position_updated"
    lane: ClassVar[Lane] = "execution"
    trade_id: str = ""


@dataclass(frozen=True)
class PositionClosed(Event):
    name: str = "position_closed"
    lane: ClassVar[Lane] = "execution"
    trade_id: str = ""


# --- System / decision events --------------------------------------------
@dataclass(frozen=True)
class DecisionGenerated(Event):
    name: str = "decision_generated"
    lane: ClassVar[Lane] = "system"
    decision_id: str = ""


@dataclass(frozen=True)
class ExitTriggered(Event):
    name: str = "exit_triggered"
    lane: ClassVar[Lane] = "system"
    trade_id: str = ""


@dataclass(frozen=True)
class ConnectionLost(Event):
    name: str = "connection_lost"
    lane: ClassVar[Lane] = "system"
    reason: str = ""


@dataclass(frozen=True)
class ConnectionRestored(Event):
    name: str = "connection_restored"
    lane: ClassVar[Lane] = "system"


@dataclass(frozen=True)
class StateReconciled(Event):
    name: str = "state_reconciled"
    lane: ClassVar[Lane] = "system"
    discrepancies: int = 0


@dataclass
class BusStats:
    published: int = 0
    delivered: int = 0
    dropped: int = 0
    reconnects: int = 0
    heartbeat_misses: int = 0
    healthy: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "published": self.published,
            "delivered": self.delivered,
            "dropped": self.dropped,
            "reconnects": self.reconnects,
            "heartbeat_misses": self.heartbeat_misses,
            "healthy": self.healthy,
        }


class EventBus:
    """Async pub/sub with priority lanes, bounded queues, and graceful drain."""

    LANES: tuple[Lane, ...] = ("market", "execution", "system")

    def __init__(self, queue_size: int = 10_000) -> None:
        self._subscribers: dict[Lane, dict[str, list[asyncio.Queue[Event]]]] = {
            lane: {} for lane in self.LANES
        }
        self._queue_size = queue_size
        self._closed = False
        self.stats = BusStats()

    def subscribe(self, name: str, lane: Lane | None = "system") -> asyncio.Queue[Event]:
        if self._closed:
            raise RuntimeError("event bus is closed")
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)
        lanes: tuple[Lane, ...] = self.LANES if lane is None else (lane,)
        for target in lanes:
            self._subscribers[target].setdefault(name, []).append(queue)
        return queue

    def _put(self, queue: asyncio.Queue[Event], event: Event) -> None:
        if queue.full():
            try:
                queue.get_nowait()
                self.stats.dropped += 1
            except asyncio.QueueEmpty:  # pragma: no cover - race guard
                pass
        queue.put_nowait(event)
        self.stats.delivered += 1

    async def publish(self, event: Event) -> None:
        if self._closed:
            raise RuntimeError("event bus is closed")
        self.stats.published += 1
        lane = getattr(event, "lane", "system")
        for queue in list(self._subscribers.get(lane, {}).get(event.name, [])):
            self._put(queue, event)

    def publish_nowait(self, event: Event) -> None:
        if self._closed:
            raise RuntimeError("event bus is closed")
        self.stats.published += 1
        lane = getattr(event, "lane", "system")
        for queue in list(self._subscribers.get(lane, {}).get(event.name, [])):
            self._put(queue, event)

    async def drain(self) -> None:
        """Stop accepting events and drain all subscriber queues."""
        self._closed = True
        for lanes in self._subscribers.values():
            for queues in lanes.values():
                for queue in queues:
                    while not queue.empty():
                        queue.get_nowait()

    def queue_depth(self) -> dict[str, int]:
        depth: dict[str, int] = {}
        for lanes in self._subscribers.values():
            for name, queues in lanes.items():
                depth[name] = depth.get(name, 0) + sum(q.qsize() for q in queues)
        return depth

    @property
    def closed(self) -> bool:
        return self._closed


EVENT_TYPES: dict[str, type[Event]] = {
    cls.name: cls
    for cls in (
        CandleClosed,
        TickerUpdated,
        TradeReceived,
        OrderBookUpdated,
        OrderSubmitted,
        OrderAcknowledged,
        OrderPartiallyFilled,
        OrderFilled,
        OrderCancelled,
        OrderRejected,
        PositionOpened,
        PositionUpdated,
        PositionClosed,
        DecisionGenerated,
        ExitTriggered,
        ConnectionLost,
        ConnectionRestored,
        StateReconciled,
    )
}
