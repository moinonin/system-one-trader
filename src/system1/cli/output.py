"""Central CLI output dispatcher (Sprint 19, docs/reporting.md).

``render(data, output_format)`` is the single exit point for command output:

- ``table`` (default for read/report commands): Rich terminal table.
- ``json``: the exact JSON payload commands emitted before Sprint 19 — valid
  JSON only, no Rich styling, machine-readable (spec §5.5).
- ``csv``: tabular records with stable headers; nested values are JSON-encoded,
  missing values render as empty cells.

``emit`` is the convenience wrapper for payloads shaped ``{"<rows_key>": [...]}``:
table mode renders the rows; json/csv modes render the full payload so the
pre-Sprint-19 JSON contract is preserved verbatim.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import typer
from rich.console import Console

from system1.cli.table import render_table

__all__ = ["render", "emit", "output_format_option"]

_VALID_FORMATS = ("table", "json", "csv")


def output_format_option(default: str = "table") -> Any:
    """Shared ``--format`` option; call once per command (Typer mutates defaults)."""
    return typer.Option(
        default,
        "--format",
        help="Output format: table, json, csv.",
    )


def _jsonify(value: Any) -> Any:
    if isinstance(value, (Decimal, date, datetime)):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    return value


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_jsonify(value))
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _to_csv(data: Any, columns: list[str] | None) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if isinstance(data, dict):
        writer.writerow(["key", "value"])
        for key, value in data.items():
            if isinstance(value, (list, dict)):
                continue
            writer.writerow([key, _csv_cell(value)])
        return buffer.getvalue()

    rows = list(data)
    keys = list(columns) if columns else []
    if not keys:
        for row in rows:
            if isinstance(row, dict):
                for key in row.keys():
                    if key not in keys:
                        keys.append(key)
    writer.writerow(keys)
    for row in rows:
        if isinstance(row, dict):
            writer.writerow([_csv_cell(row.get(key)) for key in keys])
        else:
            writer.writerow([_csv_cell(row)])
    return buffer.getvalue()


def render(
    data: Any,
    output_format: str = "table",
    *,
    title: str | None = None,
    columns: list[str] | None = None,
    summary: str | None = None,
    empty_message: str = "No records.",
    console: Any = None,
    echo: Any = None,
) -> None:
    """Dispatch ``data`` to the requested output format."""
    write = echo if echo is not None else typer.echo
    fmt = (output_format or "table").strip().lower()
    if fmt not in _VALID_FORMATS:
        fmt = "json"  # unknown formats degrade to the machine-readable mode
    if fmt == "json":
        write(json.dumps(_jsonify(data), indent=2, default=str))
    elif fmt == "csv":
        write(_to_csv(data, columns=columns))
    else:
        render_table(
            data,
            title=title,
            columns=columns,
            summary=summary,
            empty_message=empty_message,
            console=console,
        )


def emit(
    payload: dict,
    rows_key: str,
    output_format: str = "table",
    *,
    columns: list[str] | None = None,
    summary: str | None = None,
    empty_message: str = "No records.",
    console: Any = None,
    echo: Any = None,
) -> None:
    """Render ``payload[rows_key]`` as a table; keep the full payload for json.

    CSV renders the rows (stable headers via ``columns``), matching what a
    spreadsheet consumer wants; JSON preserves the full pre-Sprint-19 payload
    contract verbatim.
    """
    write = echo if echo is not None else typer.echo
    fmt = (output_format or "table").strip().lower()
    if fmt in ("table", "csv") and isinstance(payload, dict) and rows_key in payload:
        if console is None and echo is not None:
            # Table content is rendered into a buffer and written through the
            # caller's sink (test/automation injection path).
            buffer = io.StringIO()
            render_table(
                payload[rows_key],
                columns=columns,
                summary=summary,
                empty_message=empty_message,
                console=Console(file=buffer, width=200),
            )
            write(buffer.getvalue())
            return
        render(
            payload[rows_key],
            fmt,
            columns=columns,
            summary=summary,
            empty_message=empty_message,
            console=console,
        )
        return
    render(payload, fmt if fmt in _VALID_FORMATS else "json", echo=write)
