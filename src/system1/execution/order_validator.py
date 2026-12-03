"""Order validation (Spec §7.2)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from system1.core.exceptions import ExchangeError
from system1.exchange.base import ExchangeAdapter, MarketInfo, PositionInfo
from system1.execution.orders import OrderInstruction


class OrderValidationError(ValueError):
    pass


class OrderValidator:
    def __init__(self, adapter: ExchangeAdapter) -> None:
        self.adapter = adapter

    async def validate(
        self,
        instruction: OrderInstruction,
        *,
        available_balance: Decimal,
        open_positions: int,
        risk_approved: bool,
        risk_reasons: list[str] | None = None,
    ) -> OrderInstruction:
        if not risk_approved:
            raise OrderValidationError(
                f"risk rejected: {', '.join(risk_reasons or ['unknown'])}"
            )

        market = await self._get_market(instruction.symbol)
        self._check_precision(instruction, market)
        self._check_min_size(instruction, market)
        self._check_balance(instruction, available_balance)
        self._check_reduce_only(instruction)

        return instruction

    async def _get_market(self, symbol: str) -> MarketInfo:
        markets = await self.adapter.get_markets()
        for m in markets:
            if m.symbol == symbol:
                return m
        raise OrderValidationError(f"market {symbol!r} not found on exchange")

    def _check_precision(self, instruction: OrderInstruction, market: MarketInfo) -> None:
        if market.amount_precision is not None:
            quantize = Decimal("0.1") ** market.amount_precision
            if instruction.amount != instruction.amount.quantize(quantize):
                raise OrderValidationError(
                    f"amount precision exceeds {market.amount_precision} decimals"
                )
        if instruction.price is not None and market.price_precision is not None:
            quantize = Decimal("0.1") ** market.price_precision
            if instruction.price != instruction.price.quantize(quantize):
                raise OrderValidationError(
                    f"price precision exceeds {market.price_precision} decimals"
                )

    def _check_min_size(self, instruction: OrderInstruction, market: MarketInfo) -> None:
        if market.min_notional is not None and instruction.price is not None:
            notional = instruction.amount * instruction.price
            if notional < market.min_notional:
                raise OrderValidationError(
                    f"order notional {notional} < min {market.min_notional}"
                )

    def _check_balance(self, instruction: OrderInstruction, available: Decimal) -> None:
        required = instruction.amount * (instruction.price or Decimal("1"))
        if required > available:
            raise OrderValidationError(
                f"insufficient balance: need {required}, available {available}"
            )

    def _check_reduce_only(self, instruction: OrderInstruction) -> None:
        if instruction.reduce_only and instruction.trade_id is None:
            raise OrderValidationError("reduce-only order requires trade_id")


__all__ = ["OrderValidationError", "OrderValidator"]