"""SQLAlchemy ORM models for the full Spec §11.1 schema."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


PRICE = Numeric(24, 10)
QTY = Numeric(24, 10)
MONEY = Numeric(24, 10)
PCT = Numeric(12, 6)


class Base(DeclarativeBase):
    pass


class Exchange(Base):
    __tablename__ = "exchanges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    testnet: Mapped[bool] = mapped_column(Boolean, default=True)
    api_key_present: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class Market(Base):
    __tablename__ = "markets"
    __table_args__ = (
        UniqueConstraint("exchange", "symbol", name="uq_market_exchange_symbol"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    exchange: Mapped[str] = mapped_column(String(64), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    base: Mapped[str | None] = mapped_column(String(32))
    quote: Mapped[str | None] = mapped_column(String(32))
    contract_type: Mapped[str | None] = mapped_column(String(32))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    price_precision: Mapped[int | None] = mapped_column(Integer)
    amount_precision: Mapped[int | None] = mapped_column(Integer)
    min_notional: Mapped[Decimal | None] = mapped_column(MONEY)
    maker_fee: Mapped[Decimal | None] = mapped_column(PCT)
    taker_fee: Mapped[Decimal | None] = mapped_column(PCT)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Candle(Base):
    __tablename__ = "candles"
    __table_args__ = (
        UniqueConstraint(
            "exchange", "symbol", "timeframe", "timestamp", name="uq_candle_key"
        ),
        Index("ix_candle_query", "exchange", "symbol", "timeframe", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    exchange: Mapped[str] = mapped_column(String(64), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    timestamp: Mapped[int] = mapped_column(Integer, nullable=False)
    open: Mapped[Decimal] = mapped_column(PRICE, nullable=False)
    high: Mapped[Decimal] = mapped_column(PRICE, nullable=False)
    low: Mapped[Decimal] = mapped_column(PRICE, nullable=False)
    close: Mapped[Decimal] = mapped_column(PRICE, nullable=False)
    volume: Mapped[Decimal] = mapped_column(QTY, nullable=False)


class Trade(Base):
    __tablename__ = "trades"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    exchange: Mapped[str] = mapped_column(String(64), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    strategy: Mapped[str] = mapped_column(String(64), default="system1")
    timeframe: Mapped[str] = mapped_column(String(8), default="15m")
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    is_open: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    entry_price: Mapped[Decimal] = mapped_column(PRICE, nullable=False)
    exit_price: Mapped[Decimal | None] = mapped_column(PRICE)
    quantity: Mapped[Decimal] = mapped_column(QTY, nullable=False)
    stake_amount: Mapped[Decimal] = mapped_column(MONEY, nullable=False)
    leverage: Mapped[Decimal] = mapped_column(PCT, default=Decimal("1"))
    open_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    close_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    realized_profit: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    unrealized_profit: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    fees: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    funding_fees: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    stop_loss: Mapped[Decimal | None] = mapped_column(PRICE)
    take_profit: Mapped[Decimal | None] = mapped_column(PRICE)
    exit_reason: Mapped[str | None] = mapped_column(String(64))
    trading_mode: Mapped[str] = mapped_column(String(16), default="paper")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    orders: Mapped[list["Order"]] = relationship(back_populates="trade")
    events: Mapped[list["TradeEvent"]] = relationship(back_populates="trade")


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        UniqueConstraint("client_order_id", name="uq_order_client_order_id"),
        UniqueConstraint(
            "exchange", "exchange_order_id", name="uq_order_exchange_order_id"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    trade_id: Mapped[str | None] = mapped_column(
        ForeignKey("trades.id"), nullable=True, index=True
    )
    exchange: Mapped[str] = mapped_column(String(64), nullable=False)
    exchange_order_id: Mapped[str | None] = mapped_column(String(128), index=True)
    client_order_id: Mapped[str] = mapped_column(String(64), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    order_type: Mapped[str] = mapped_column(String(16), nullable=False)
    price: Mapped[Decimal | None] = mapped_column(PRICE)
    average_price: Mapped[Decimal | None] = mapped_column(PRICE)
    amount: Mapped[Decimal] = mapped_column(QTY, nullable=False)
    filled: Mapped[Decimal] = mapped_column(QTY, default=Decimal("0"))
    remaining: Mapped[Decimal] = mapped_column(QTY, default=Decimal("0"))
    cost: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    fee: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    status: Mapped[str] = mapped_column(String(24), default="CREATED", index=True)
    reduce_only: Mapped[bool] = mapped_column(Boolean, default=False)
    trading_mode: Mapped[str] = mapped_column(String(16), default="paper")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
    filled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    trade: Mapped[Trade | None] = relationship(back_populates="orders")
    events: Mapped[list["OrderEvent"]] = relationship(back_populates="order")


class TradeEvent(Base):
    __tablename__ = "trade_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trade_id: Mapped[str] = mapped_column(ForeignKey("trades.id"), index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    trade: Mapped[Trade] = relationship(back_populates="events")


class OrderEvent(Base):
    __tablename__ = "order_events"
    __table_args__ = (
        UniqueConstraint(
            "exchange", "exchange_event_id", name="uq_order_event_exchange_event"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.id"), index=True)
    exchange: Mapped[str] = mapped_column(String(64), nullable=False)
    exchange_event_id: Mapped[str | None] = mapped_column(String(128))
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    order: Mapped[Order] = relationship(back_populates="events")


class System1Decision(Base):
    __tablename__ = "system1_decisions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    decision_type: Mapped[str] = mapped_column(String(16), default="entry")
    action: Mapped[str] = mapped_column(String(24), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(PCT, nullable=False)
    probability_profitable: Mapped[Decimal] = mapped_column(PCT, default=Decimal("0"))
    expected_return: Mapped[Decimal] = mapped_column(PCT, default=Decimal("0"))
    estimated_risk: Mapped[Decimal] = mapped_column(PCT, default=Decimal("0"))
    recommended_stake: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    recommended_leverage: Mapped[Decimal] = mapped_column(PCT, default=Decimal("1"))
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_version: Mapped[str] = mapped_column(String(32), nullable=False)
    reason_codes: Mapped[list[str]] = mapped_column(JSON, default=list)
    action_probabilities: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    trade_id: Mapped[str | None] = mapped_column(String(36))
    inference_latency_ms: Mapped[Decimal] = mapped_column(PCT, default=Decimal("0"))
    trading_mode: Mapped[str] = mapped_column(String(16), default="paper")


class ModelRecord(Base):
    __tablename__ = "model_registry"
    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_model_name_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="inactive", index=True)
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    dataset_reference: Mapped[str | None] = mapped_column(String(512))
    training_period: Mapped[str | None] = mapped_column(String(128))
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PairLock(Base):
    __tablename__ = "pairlocks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    reason: Mapped[str] = mapped_column(String(255), default="")
    until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TradeCustomData(Base):
    __tablename__ = "trade_custom_data"
    __table_args__ = (
        UniqueConstraint("trade_id", "key", name="uq_trade_custom_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trade_id: Mapped[str] = mapped_column(ForeignKey("trades.id"), index=True)
    key: Mapped[str] = mapped_column(String(128), nullable=False)
    value: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class SystemConfig(Base):
    __tablename__ = "system_config"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    start: Mapped[str] = mapped_column(String(32), nullable=False)
    end: Mapped[str] = mapped_column(String(32), nullable=False)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(24), default="completed")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EquitySnapshot(Base):
    __tablename__ = "equity_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    equity: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    balance: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    exposure: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    unrealized_pnl: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))
    realized_pnl: Mapped[Decimal] = mapped_column(MONEY, default=Decimal("0"))


ALL_TABLES = [
    Exchange,
    Market,
    Candle,
    Trade,
    Order,
    TradeEvent,
    OrderEvent,
    System1Decision,
    ModelRecord,
    PairLock,
    TradeCustomData,
    SystemConfig,
    BacktestRun,
    EquitySnapshot,
]
