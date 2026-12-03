"""Bybit WebSocket streaming with reconnect and dedupe (Spec §6.2)."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from system1.core.events import (
    CandleClosed,
    ConnectionLost,
    ConnectionRestored,
    Event,
    EventBus,
    OrderFilled,
    OrderPartiallyFilled,
    OrderRejected,
    PositionUpdated,
    TickerUpdated,
    TradeReceived,
)

CHANNEL_LIMIT = 10_000


@dataclass
class StreamStats:
    connected: bool = False
    reconnects: int = 0
    messages: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    heartbeat_misses: int = 0
    last_message_at: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "reconnects": self.reconnects,
            "messages": self.messages,
            "duplicates": self.duplicates,
            "out_of_order": self.out_of_order,
            "heartbeat_misses": self.heartbeat_misses,
            "last_message_at": self.last_message_at,
        }


class BybitWebSocketClient:
    """Public + private Bybit streams mapped onto the platform event bus."""

    def __init__(
        self,
        *,
        symbols: list[str],
        timeframes: list[str],
        bus: EventBus | None = None,
        testnet: bool = True,
        api_key: str | None = None,
        api_secret: str | None = None,
        heartbeat_timeout: float = 30.0,
        websocket_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.symbols = symbols
        self.timeframes = timeframes
        self.bus = bus or EventBus()
        self.testnet = testnet
        self.api_key = api_key
        self.api_secret = api_secret
        self.heartbeat_timeout = heartbeat_timeout
        self._factory = websocket_factory
        self.stats = StreamStats()
        self._seen: dict[str, int] = {}
        self._last_ts: dict[str, int] = {}
        self._stop = asyncio.Event()
        self._ws: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @staticmethod
    def _bybit_interval(timeframe: str) -> str:
        """Bybit v5 expects numeric minutes ('15'), not '15m'."""
        tf = (timeframe or "15m").strip().lower()
        if tf.isdigit():
            return tf
        if tf.endswith("m") and tf[:-1].isdigit():
            return tf[:-1]
        if tf.endswith("h") and tf[:-1].isdigit():
            return str(int(tf[:-1]) * 60)
        if tf.endswith("d") and tf[:-1].isdigit():
            return "D"
        if tf.endswith("w") and tf[:-1].isdigit():
            return "W"
        return "15"

    def _publish_threadsafe(self, event: Event) -> None:
        """pybit callbacks run on an OS thread; hop back onto the event loop."""
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(self.bus.publish_nowait, event)
                return
            except RuntimeError:  # loop closed while shutting down
                pass
        self.bus.publish_nowait(event)

    # --- message handling (unit-testable) --------------------------------
    @staticmethod
    def _symbol_from_topic(topic: str) -> str:
        parts = topic.split(".")
        raw = parts[-1] if parts else topic
        for quote in ("USDT", "USDC", "USD"):
            if raw.endswith(quote) and len(raw) > len(quote):
                return f"{raw[: -len(quote)]}/{quote}:{quote}"
        return raw

    def handle_message(self, message: dict[str, Any]) -> list[Event]:
        topic = str(message.get("topic", ""))
        events: list[Event] = []
        data = message.get("data") or []
        if not topic:
            return events
        self.stats.messages += 1
        self.stats.last_message_at = time.time()

        if topic.startswith("kline."):
            _, timeframe, _raw_symbol = (topic.split(".") + ["", "", ""])[:3]
            for item in data:
                start = int(item.get("start", item.get("timestamp", 0)))
                key = f"{topic}:{start}:{item.get('confirm')}"
                if not self._accept(key, start):
                    continue
                if not item.get("confirm", True):
                    continue
                event = CandleClosed(
                    symbol=self._symbol_from_topic(topic),
                    timeframe=timeframe or "",
                    timestamp=start,
                    payload={
                        "open": float(item.get("open", 0)),
                        "high": float(item.get("high", 0)),
                        "low": float(item.get("low", 0)),
                        "close": float(item.get("close", 0)),
                        "volume": float(item.get("volume", 0)),
                    },
                )
                events.append(event)
        elif topic.startswith("tickers."):
            symbol = self._symbol_from_topic(topic)
            for item in data:
                ts = int(item.get("timestamp", 0))
                key = f"{topic}:{ts}:{item.get('lastPrice')}"
                if not self._accept(key, ts):
                    continue
                events.append(
                    TickerUpdated(
                        symbol=symbol,
                        last=float(item.get("lastPrice", 0) or 0),
                        payload=item,
                    )
                )
        elif topic.startswith("publicTrade."):
            symbol = self._symbol_from_topic(topic)
            for item in data:
                key = f"{topic}:{item.get('i', item.get('execId', ''))}"
                if not self._accept(key, int(item.get("T", 0))):
                    continue
                events.append(
                    TradeReceived(
                        symbol=symbol,
                        price=float(item.get("p", 0) or 0),
                        quantity=float(item.get("v", 0) or 0),
                        payload=item,
                    )
                )
        elif topic.startswith("order"):
            for item in data:
                key = f"{topic}:{item.get('orderId')}:{item.get('updatedTime', item.get('createdTime'))}:{item.get('orderStatus')}"
                if not self._accept(key, int(item.get("updatedTime", 0) or 0)):
                    continue
                status = str(item.get("orderStatus", "")).lower()
                order_id = str(item.get("orderId", ""))
                if status in {"filled"}:
                    events.append(OrderFilled(order_id=order_id, payload=item))
                elif status in {"partiallyfilled", "partially_filled"}:
                    events.append(
                        OrderPartiallyFilled(
                            order_id=order_id,
                            filled=item.get("cumExecQty", 0),
                            payload=item,
                        )
                    )
                elif status in {"rejected", "cancelled"}:
                    events.append(
                        OrderRejected(
                            order_id=order_id,
                            reason=str(item.get("rejectReason", status)),
                            payload=item,
                        )
                    )
        elif topic.startswith("position"):
            for item in data:
                key = f"{topic}:{item.get('symbol')}:{item.get('updatedTime', item.get('seq'))}"
                if not self._accept(key, int(item.get("updatedTime", 0) or 0)):
                    continue
                events.append(PositionUpdated(trade_id=str(item.get("symbol", "")), payload=item))

        for event in events:
            self._publish_threadsafe(event)
        return events

    def _accept(self, key: str, ts: int) -> bool:
        if key in self._seen:
            self.stats.duplicates += 1
            return False
        self._seen[key] = ts
        if len(self._seen) > CHANNEL_LIMIT:
            for old in list(self._seen)[: CHANNEL_LIMIT // 2]:
                self._seen.pop(old, None)
        # Per-topic monotonic check
        topic = key.split(":", 1)[0]
        last = self._last_ts.get(topic)
        if last is not None and ts and ts < last:
            self.stats.out_of_order += 1
            return False
        if ts:
            self._last_ts[topic] = ts
        return True

    # --- lifecycle --------------------------------------------------------
    def _build_websocket(self) -> Any:
        if self._factory is not None:
            return self._factory()
        try:
            from pybit.unified_trading import WebSocket
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pybit is required for WebSocket streaming") from exc
        return WebSocket(
            testnet=self.testnet,
            channel_type="linear",
            api_key=self.api_key,
            api_secret=self.api_secret,
        )

    def _subscribe(self, ws: Any) -> None:
        for symbol in self.symbols:
            raw = symbol.replace("/", "").split(":")[0]
            ws.ticker_stream(symbol=raw, callback=self.handle_message)
            ws.public_trade_stream(symbol=raw, callback=self.handle_message)
            for timeframe in self.timeframes:
                ws.kline_stream(
                    interval=self._bybit_interval(timeframe),
                    symbol=raw,
                    callback=self.handle_message,
                )
        # Private streams are only available with credentials.
        if self.api_key and self.api_secret:
            ws.order_stream(callback=self.handle_message)
            ws.position_stream(callback=self.handle_message)

    async def run(self, duration_s: float | None = None) -> None:
        started = time.time()
        backoff = 1.0
        self._loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            if duration_s is not None and time.time() - started >= duration_s:
                break
            try:
                self._ws = self._build_websocket()
                self._subscribe(self._ws)
                self.stats.connected = True
                if self.stats.reconnects:
                    self.bus.publish_nowait(ConnectionRestored())
                # pybit runs its own loop; poll heartbeat for integrity reporting.
                while not self._stop.is_set():
                    await asyncio.sleep(0.5)
                    if duration_s is not None and time.time() - started >= duration_s:
                        break
                    last = self.stats.last_message_at
                    if last is not None and time.time() - last > self.heartbeat_timeout:
                        self.stats.heartbeat_misses += 1
                        raise TimeoutError("heartbeat timeout")
                break
            except Exception as exc:
                self.stats.connected = False
                self.bus.publish_nowait(ConnectionLost(reason=str(exc)))
                self._close_ws()
                self.stats.reconnects += 1
                await asyncio.sleep(min(30.0, backoff))
                backoff = min(30.0, backoff * 2)
        self.stats.connected = False
        self._close_ws()

    def _close_ws(self) -> None:
        if self._ws is not None:
            try:
                self._ws.exit()
            except Exception:
                pass
            self._ws = None

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict[str, Any]:
        status = self.stats.as_dict()
        status["symbols"] = self.symbols
        status["timeframes"] = self.timeframes
        status["healthy"] = bool(
            self.stats.connected
            and self.stats.last_message_at is not None
            and time.time() - self.stats.last_message_at <= self.heartbeat_timeout
        )
        return status
