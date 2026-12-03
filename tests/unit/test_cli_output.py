"""Unit tests for the centralized CLI output renderer (Sprint 19).

Spec: docs/reporting.md — Rich tables by default, clean JSON and CSV modes,
formatting helpers, column selection, empty states, Decimal precision.
"""
from __future__ import annotations

import io
import json
from decimal import Decimal

import pytest
from rich.console import Console

from system1.cli import output
from system1.cli.formatters import (
    format_money,
    format_number,
    format_pct,
    format_timestamp,
    pnl_style,
    side_style,
    state_style,
    to_float,
)
from system1.cli.table import render_table


def _echo_sink(buf: io.StringIO):
    def echo(text: str = "") -> None:
        buf.write(str(text) + "\n")

    return echo


def _render_text(data, **kwargs) -> str:
    buf = io.StringIO()
    render_table(data, console=Console(file=buf, width=200, legacy_windows=False), **kwargs)
    return buf.getvalue()


# --- formatters ---------------------------------------------------------------


def test_format_number_thousands_and_decimals():
    assert format_number("3807.69") == "3,807.69"
    assert format_number(1234567.891, decimals=3) == "1,234,567.891"
    assert format_number(None) == ""
    assert format_number("") == ""


def test_to_float_tolerates_decimal_str_and_none():
    assert to_float(Decimal("5.283943")) == pytest.approx(5.283943)
    assert to_float(" -0.5 ") == pytest.approx(-0.5)
    assert to_float(None) is None
    assert to_float("not-a-number") is None


def test_signed_pnl_and_pct_formatting():
    assert format_number(0.9391, decimals=4, signed=True) == "+0.9391"
    assert format_number(-0.5575, decimals=4, signed=True) == "-0.5575"
    assert format_pct(0.047) == "+4.70%"
    assert format_pct(-0.0007, decimals=3) == "-0.070%"


def test_money_format():
    assert format_money(1234567.891) == "1,234,567.89"
    assert format_money("0") == "0.00"


def test_timestamp_formatting():
    assert format_timestamp("2026-12-03 18:46:03.676158") == "2026-12-03 18:46"
    assert format_timestamp("2026-12-03T18:46:03+00:00") == "2026-12-03 18:46"
    assert format_timestamp(None) == ""
    assert format_timestamp("not-a-date") == "not-a-date"


def test_pnl_side_state_styles():
    assert pnl_style(1.5) == "green"
    assert pnl_style(-1.5) == "red"
    assert pnl_style(0) == "dim"
    assert pnl_style(None) == ""
    assert side_style("long") == "green"
    assert side_style("SHORT") == "red"
    assert state_style("open") == "green"
    assert state_style("closed") == "red"
    assert state_style("unknown") == ""


# --- table rendering ----------------------------------------------------------


SAMPLE_ROWS = [
    {
        "symbol": "ETC/USDC:USDC",
        "side": "short",
        "is_open": 1,
        "entry_price": "5.283943",
        "stake_amount": "761.54",
        "realized_profit": "0.28",
        "open_date": "2026-12-03 18:46:03.676158",
        "internal_id": "ea66d0ef-08aa-414b-be00-b514b01717bc",
    },
    {
        "symbol": "BTC/USDT:USDT",
        "side": "long",
        "is_open": 0,
        "entry_price": "53146.1271",
        "stake_amount": "89.68",
        "realized_profit": "-100.7903",
        "open_date": "2026-12-03 14:15:04",
        "internal_id": "bd92fc50-7bff-49e7-bc8c-c80eee11e278",
    },
]

TRADE_COLUMNS = [
    "symbol", "side", "is_open", "entry_price", "exit_price", "quantity",
    "stake_amount", "realized_profit", "fees", "timeframe", "exit_reason",
]


def test_table_renders_headers_and_values():
    text = _render_text(SAMPLE_ROWS, columns=TRADE_COLUMNS)
    assert "Symbol" in text and "Side" in text and "Exit Reason" in text
    assert "ETC/USDC:USDC" in text
    assert "BTC/USDT:USDT" in text
    assert "OPEN" in text and "CLOSED" in text
    # numeric formatting applied
    assert "761.54" in text and "3,814.81" not in text


def test_table_column_selection_drops_uuids():
    text = _render_text(SAMPLE_ROWS, columns=TRADE_COLUMNS)
    assert "internal_id" not in text
    assert "ea66d0ef" not in text


def test_table_empty_state():
    text = _render_text([], columns=TRADE_COLUMNS, empty_message="No open trades.")
    assert "No open trades." in text


def test_table_summary_line():
    text = _render_text(SAMPLE_ROWS, columns=TRADE_COLUMNS, summary="2 trades")
    assert "2 trades" in text


def test_table_summary_renders_above_table():
    text = _render_text(SAMPLE_ROWS, columns=TRADE_COLUMNS, summary="2 trades")
    assert text.index("2 trades") < text.index("Symbol")


def test_table_from_dict_is_key_value():
    text = _render_text({"status": "running", "open_positions": 2})
    assert "Status" in text and "running" in text
    assert "Open Positions" in text and "2" in text


def test_table_missing_fields_render_blank():
    text = _render_text([{"symbol": "X/USDC:USDC", "exit_price": None}], columns=TRADE_COLUMNS)
    assert "X/USDC:USDC" in text


def test_decimal_precision_in_table():
    text = _render_text([{"symbol": "X", "stake_amount": Decimal("3807.69")}], columns=["symbol", "stake_amount"])
    assert "3,807.69" in text


# --- output dispatcher: json / csv -------------------------------------------


def test_render_json_is_clean_and_backward_compatible():
    buf = io.StringIO()
    payload = {"trades": SAMPLE_ROWS, "count": 2, "fee": Decimal("0.84")}
    output.render(payload, "json", echo=_echo_sink(buf))
    out = buf.getvalue()
    parsed = json.loads(out)  # valid JSON, no Rich decoration
    assert parsed["count"] == 2
    assert parsed["trades"][0]["symbol"] == "ETC/USDC:USDC"
    assert parsed["fee"] == "0.84"  # Decimal -> str
    assert "│" not in out and "━" not in out


def test_render_csv_from_list_of_dicts():
    buf = io.StringIO()
    output.render(SAMPLE_ROWS, "csv", columns=["symbol", "side", "exit_price"], echo=_echo_sink(buf))
    lines = buf.getvalue().strip().splitlines()
    assert lines[0] == "symbol,side,exit_price"
    assert lines[1] == "ETC/USDC:USDC,short,"
    assert lines[2] == "BTC/USDT:USDT,long,"


def test_render_csv_nested_and_missing_values():
    row = {"symbol": "X", "meta": {"a": 1}, "tags": [1, 2], "missing": None}
    buf = io.StringIO()
    output.render([row], "csv", columns=["symbol", "meta", "tags", "missing"], echo=_echo_sink(buf))
    lines = buf.getvalue().strip().splitlines()
    assert lines[0] == "symbol,meta,tags,missing"
    assert lines[1] == 'X,"{""a"": 1}","[1, 2]",'


def test_render_csv_from_dict_is_key_value():
    buf = io.StringIO()
    output.render({"balance": "10000.00", "open_positions": 2}, "csv", echo=_echo_sink(buf))
    lines = buf.getvalue().strip().splitlines()
    assert lines[0] == "key,value"
    assert "balance,10000.00" in lines


def test_render_unknown_format_defaults_to_json_payload_shape():
    buf = io.StringIO()
    output.render({"a": 1}, "yaml", echo=_echo_sink(buf))  # falls back to json
    assert json.loads(buf.getvalue()) == {"a": 1}


def test_emit_uses_rows_key_for_table_and_full_payload_otherwise():
    buf = io.StringIO()
    payload = {"trades": SAMPLE_ROWS, "count": 2}
    output.emit(payload, "trades", "table", columns=TRADE_COLUMNS, echo=_echo_sink(buf))
    assert "ETC/USDC:USDC" in buf.getvalue()

    buf2 = io.StringIO()
    output.emit(payload, "trades", "json", echo=_echo_sink(buf2))
    assert json.loads(buf2.getvalue()) == {"trades": SAMPLE_ROWS, "count": 2}
