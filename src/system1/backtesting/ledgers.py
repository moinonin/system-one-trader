"""Ledger adapters: recorded-fill input for the replay engine (Sprint 20).

Adapters expose **recorded fill prices only** — entry/exit prices, quantity,
fees, direction, dates. Whole-hold excursion fields (``max_rate``/``min_rate``)
are post-close knowledge (lookahead leakage; see
``rosolver_study/candle_height_expret_gate/reports/REBUTTAL.md``) and are
deliberately not mapped.

Both adapters open their SQLite file in read-only URI mode: replay never
writes to a ledger, including the running trader's own database.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

__all__ = ["RecordedTrade", "System1LedgerAdapter", "FreqtradeLedgerAdapter"]


@dataclass(frozen=True)
class RecordedTrade:
    """One closed trade as recorded by a ledger (no derived values)."""

    trade_id: str
    symbol: str
    side: str  # long / short
    timeframe: str
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    fees: Decimal  # recorded total of both legs
    realized_profit: Decimal  # recorded net
    # Funding flow signed from the position's perspective (positive =
    # received) and already included in the ledger's recorded net.
    funding_fees: Decimal = Decimal("0")
    open_date: str | None = None
    close_date: str | None = None
    exit_reason: str | None = None
    stake_amount: Decimal | None = None
    leverage: Decimal | None = None


def _dec(value: object) -> Decimal:
    if value is None:
        return Decimal("0")
    return Decimal(str(value))


def _opt_dec(value: object) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value))


def _opt_str(value: object) -> str | None:
    return None if value is None else str(value)


def _connect_ro(path: str | Path) -> sqlite3.Connection:
    uri = f"file:{Path(path).resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _row_get(row: sqlite3.Row, key: str, default: object = None) -> object:
    """Tolerant field access: variant ledgers may omit optional columns."""
    try:
        value = row[key]
    except (IndexError, KeyError):
        return default
    return default if value is None else value


class System1LedgerAdapter:
    """Reads closed trades from the platform's own ledger (``data/system1.db``)."""

    def __init__(self, path: str | Path, *, include_open: bool = False) -> None:
        self.path = Path(path)
        self.include_open = include_open

    def load(self) -> list[RecordedTrade]:
        con = _connect_ro(self.path)
        try:
            rows = con.execute(
                "SELECT * FROM trades ORDER BY COALESCE(close_date, open_date)"
            ).fetchall()
        finally:
            con.close()
        trades = []
        for row in rows:
            is_open = _row_get(row, "is_open", 0)
            exit_price = row["exit_price"] if "exit_price" in row.keys() else None
            if not self.include_open and (is_open or exit_price is None):
                continue
            trades.append(
                RecordedTrade(
                    trade_id=str(_row_get(row, "id")),
                    symbol=str(_row_get(row, "symbol")),
                    side=str(_row_get(row, "side", "long")),
                    timeframe=str(_row_get(row, "timeframe", "")),
                    entry_price=_dec(row["entry_price"]),
                    exit_price=_dec(exit_price),
                    quantity=_dec(row["quantity"]),
                    fees=_dec(_row_get(row, "fees")),
                    realized_profit=_dec(_row_get(row, "realized_profit")),
                    funding_fees=_dec(_row_get(row, "funding_fees")),
                    open_date=_opt_str(_row_get(row, "open_date")),
                    close_date=_opt_str(_row_get(row, "close_date")),
                    exit_reason=_opt_str(_row_get(row, "exit_reason")),
                    stake_amount=_opt_dec(_row_get(row, "stake_amount")),
                    leverage=_opt_dec(_row_get(row, "leverage")),
                )
            )
        return trades


class FreqtradeLedgerAdapter:
    """Reads closed trades from a Freqtrade-format sqlite ledger.

    Generic input for external traders: ``tradesv3*.sqlite`` with
    ``open_rate``/``close_rate``/``fee_open_cost``/``fee_close_cost``/
    ``close_profit_abs``. Recorded absolute fee costs are used as-is; the
    reconciliation report surfaces their rate vs our cost model.
    """

    def __init__(self, path: str | Path, *, include_open: bool = False) -> None:
        self.path = Path(path)
        self.include_open = include_open

    def load(self) -> list[RecordedTrade]:
        con = _connect_ro(self.path)
        try:
            rows = con.execute(
                "SELECT * FROM trades ORDER BY COALESCE(close_date, open_date)"
            ).fetchall()
        finally:
            con.close()
        trades = []
        for row in rows:
            is_open = _row_get(row, "is_open", 0)
            close_rate = row["close_rate"] if "close_rate" in row.keys() else None
            if not self.include_open and (is_open or close_rate is None):
                continue
            fees = _dec(_row_get(row, "fee_open_cost")) + _dec(_row_get(row, "fee_close_cost"))
            trades.append(
                RecordedTrade(
                    trade_id=str(_row_get(row, "id")),
                    symbol=str(_row_get(row, "pair")),
                    side="short" if _row_get(row, "is_short", 0) else "long",
                    timeframe=str(_row_get(row, "timeframe", "")),
                    entry_price=_dec(row["open_rate"]),
                    exit_price=_dec(close_rate),
                    quantity=_dec(row["amount"]),
                    fees=fees,
                    realized_profit=_dec(_row_get(row, "close_profit_abs")),
                    funding_fees=_dec(_row_get(row, "funding_fees")),
                    open_date=_opt_str(_row_get(row, "open_date")),
                    close_date=_opt_str(_row_get(row, "close_date")),
                    exit_reason=_opt_str(_row_get(row, "exit_reason")),
                    stake_amount=_opt_dec(_row_get(row, "stake_amount")),
                    leverage=_opt_dec(_row_get(row, "leverage")),
                )
            )
        return trades
