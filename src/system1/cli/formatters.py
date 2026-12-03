"""Reusable display formatting for CLI output (Sprint 19, docs/reporting.md).

Presentation-only helpers: trading values stay Decimal end-to-end
(spec §11.2) and are converted solely at the display edge.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

__all__ = [
    "to_float",
    "format_number",
    "format_money",
    "format_pct",
    "format_timestamp",
    "pnl_style",
    "side_style",
    "state_style",
]


def to_float(value: Any) -> float | None:
    """Tolerant numeric parse for display: accepts Decimal/int/float/str."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_number(
    value: Any, decimals: int = 2, thousands: bool = True, signed: bool = False
) -> str:
    """Format a numeric display value; blank for None/missing."""
    number = to_float(value)
    if number is None:
        return ""
    body = f"{number:,.{decimals}f}" if thousands else f"{number:.{decimals}f}"
    if signed and number > 0:
        body = f"+{body}"
    return body


def format_money(value: Any, decimals: int = 2) -> str:
    return format_number(value, decimals=decimals, thousands=True)


def format_pct(value: Any, decimals: int = 2, signed: bool = True) -> str:
    number = to_float(value)
    if number is None:
        return ""
    body = format_number(number * 100.0, decimals=decimals, signed=signed)
    return f"{body}%"


def format_timestamp(value: Any) -> str:
    """Render ISO/SQLite timestamps as ``YYYY-MM-DD HH:MM``; passthrough otherwise."""
    if value is None or value == "":
        return ""
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return str(value)
    return parsed.strftime("%Y-%m-%d %H:%M")


def pnl_style(value: Any) -> str:
    """Rich style for a signed P&L cell: green positive, red negative."""
    number = to_float(value)
    if number is None:
        return ""
    if number > 0:
        return "green"
    if number < 0:
        return "red"
    return "dim"


def side_style(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text == "long" or text == "buy":
        return "green"
    if text == "short" or text == "sell":
        return "red"
    return ""


def state_style(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"open", "active", "running", "filled", "approved"}:
        return "green"
    if text in {"closed", "inactive", "stopped", "rejected", "cancelled", "halted"}:
        return "red"
    return ""
