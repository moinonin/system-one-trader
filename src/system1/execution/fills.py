"""Fill aggregation and accounting (Spec §7.1)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any


def aggregate_fills(fills: list[dict[str, Any]]) -> dict[str, Decimal]:
    """Aggregate multiple fills into average price, total quantity, total fees."""
    if not fills:
        return {"quantity": Decimal("0"), "average_price": Decimal("0"), "fees": Decimal("0")}
    total_qty = Decimal("0")
    total_cost = Decimal("0")
    total_fees = Decimal("0")
    for fill in fills:
        qty = Decimal(str(fill.get("qty", fill.get("quantity", 0))))
        price = Decimal(str(fill.get("price", 0)))
        fee = Decimal(str(fill.get("fee", 0)))
        total_qty += qty
        total_cost += qty * price
        total_fees += fee
    avg_price = total_cost / total_qty if total_qty > 0 else Decimal("0")
    return {
        "quantity": total_qty,
        "average_price": avg_price,
        "fees": total_fees,
    }


def realised_pnl(
    side: str,  # long / short
    entry_price: Decimal,
    exit_price: Decimal,
    quantity: Decimal,
    entry_fees: Decimal = Decimal("0"),
    exit_fees: Decimal = Decimal("0"),
    funding_fees: Decimal = Decimal("0"),
) -> tuple[Decimal, Decimal]:
    """Return (gross_pnl, net_pnl)."""
    if side == "long":
        gross = (exit_price - entry_price) * quantity
    else:
        gross = (entry_price - exit_price) * quantity
    net = gross - entry_fees - exit_fees - funding_fees
    return gross, net


def update_position_from_fills(
    *,
    position_qty: Decimal,
    position_avg_price: Decimal,
    position_side: str,
    fill_qty: Decimal,
    fill_price: Decimal,
    fill_side: str,  # buy / sell
) -> tuple[Decimal, Decimal]:
    """Update position quantity and average price after a fill.
    
    Returns (new_qty, new_avg_price). Side is 'long' or 'short'.
    Fill side is 'buy' or 'sell'.
    """
    if fill_side == "buy":
        if position_side == "long" or position_qty == 0:
            # Adding to long or opening long
            new_qty = position_qty + fill_qty
            if new_qty == 0:
                new_avg = Decimal("0")
            else:
                new_avg = (position_avg_price * position_qty + fill_price * fill_qty) / new_qty
        else:  # short, reducing
            new_qty = position_qty - fill_qty
            new_avg = position_avg_price
    else:  # sell
        if position_side == "short" or position_qty == 0:
            new_qty = position_qty + fill_qty
            if new_qty == 0:
                new_avg = Decimal("0")
            else:
                new_avg = (position_avg_price * position_qty + fill_price * fill_qty) / new_qty
        else:  # long, reducing
            new_qty = position_qty - fill_qty
            new_avg = position_avg_price
    return new_qty, new_avg


__all__ = [
    "aggregate_fills",
    "realised_pnl",
    "update_position_from_fills",
]