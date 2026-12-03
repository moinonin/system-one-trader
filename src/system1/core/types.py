"""Shared type aliases and small value objects."""
from __future__ import annotations

from decimal import Decimal
from typing import TypeAlias

Symbol: TypeAlias = str
TimeframeName: TypeAlias = str
TimestampMs: TypeAlias = int
Money: TypeAlias = Decimal
