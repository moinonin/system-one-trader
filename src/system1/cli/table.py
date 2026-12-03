"""Rich-based terminal table rendering (Sprint 19, docs/reporting.md)."""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from rich import box
from rich.console import Console
from rich.table import Table

from system1.cli.formatters import (
    format_number,
    format_timestamp,
    pnl_style,
    side_style,
    state_style,
    to_float,
)

__all__ = ["render_table"]

_HEADER_OVERRIDES = {"is_open": "Status"}
_TIMESTAMP_SUFFIXES = ("_date", "_at", "timestamp")
_PNL_KEY_PREFIXES = ("pnl",)
_PNL_KEYS = {
    "realized_profit",
    "unrealized_profit",
    "net_profit",
    "avg_trade",
    "avg_win",
    "avg_loss",
}

console = Console()


def _is_pnl_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _PNL_KEYS or any(
        lowered.startswith(prefix) or f"_{prefix}" in lowered for prefix in _PNL_KEY_PREFIXES
    )


def _is_timestamp_key(key: str) -> bool:
    lowered = key.lower()
    return lowered == "timestamp" or lowered.endswith(_TIMESTAMP_SUFFIXES)


def _header(key: str) -> str:
    return _HEADER_OVERRIDES.get(key, key.replace("_", " ").title())


def _infer_keys(rows: Sequence[dict]) -> list[str]:
    keys: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    return keys


def _is_integer_value(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    text = str(value).strip()
    return text.lstrip("-").isdigit() if text else False


def _format_cell(key: str, value: Any) -> str:
    if value is None:
        return ""
    lowered = key.lower()
    if key == "is_open":
        text = "OPEN" if to_float(value) else "CLOSED"
        style = state_style("open" if to_float(value) else "closed")
        return f"[{style}]{text}[/]" if style else text
    if lowered in {"side", "direction"}:
        text = str(value).upper()
        style = side_style(value)
        return f"[{style}]{text}[/]" if style else text
    if _is_pnl_key(lowered):
        style = pnl_style(value)
        text = format_number(value, decimals=4, thousands=True, signed=True)
        return f"[{style}]{text}[/]" if style else text
    if _is_timestamp_key(lowered):
        return format_timestamp(value)
    if _is_integer_value(value):
        return format_number(value, decimals=0)
    number = to_float(value)
    if number is not None and str(value).strip() != "":
        decimals = 0 if number == int(number) else 4
        return format_number(value, decimals=decimals, thousands=True)
    return str(value)


def _justify(key: str, rows: Sequence[dict]) -> Any:
    if key == "is_open":
        return "center"
    values = [to_float(row.get(key)) for row in rows]
    present = [v for v in values if v is not None]
    if present and len(present) == len([row for row in rows if row.get(key) not in (None, "")]):
        return "right"
    return "left"


def _flatten_kv(data: dict, prefix: str = "", depth: int = 0) -> list[tuple[str, Any]]:
    """Flatten nested status dicts to dotted keys (depth-bounded); lists skipped."""
    flat: list[tuple[str, Any]] = []
    for key, value in data.items():
        label = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and depth < 2:
            flat.extend(_flatten_kv(value, label, depth + 1))
        elif isinstance(value, (list, tuple)):
            if value and all(not isinstance(item, (dict, list, tuple)) for item in value):
                flat.append((label, ", ".join(str(item) for item in value)))
            # non-scalar lists stay out of the KV view
        else:
            flat.append((label, value))
    return flat


def render_table(
    data: Any,
    *,
    title: str | None = None,
    columns: Sequence[str] | None = None,
    header_overrides: dict[str, str] | None = None,
    summary: str | None = None,
    empty_message: str = "No records.",
    console: Console | None = None,
) -> None:
    """Render ``data`` as a human-readable Rich table (dict -> Key/Value).

    The ``summary`` header line prints above the table (docs/reporting.md §4).
    """
    out = console or console_for_width()
    overrides = {**_HEADER_OVERRIDES, **(header_overrides or {})}

    if isinstance(data, dict):
        if summary:
            out.print(f"[dim]{summary}[/dim]")
        table = Table(title=title, box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("Key", style="bold")
        table.add_column("Value")
        for key, value in _flatten_kv(data):
            label = key if "." in key else _header(key)
            table.add_row(label, _format_cell(key.rsplit(".", 1)[-1], value))
        out.print(table)
        return

    rows = list(data)
    if summary:
        out.print(f"[dim]{summary}[/dim]")
    if not rows:
        out.print(f"[dim]{empty_message}[/dim]")
        return

    keys = list(columns) if columns else _infer_keys(rows)
    table = Table(title=title, box=box.SIMPLE_HEAD, header_style="bold")
    for key in keys:
        header = overrides.get(key, _header(key))
        table.add_column(header, justify=_justify(key, rows), overflow="fold")
    for row in rows:
        if not isinstance(row, dict):
            table.add_row(str(row))
            continue
        table.add_row(*[_format_cell(key, row.get(key)) for key in keys])
    out.print(table)


def console_for_width() -> Console:
    """Terminal-aware console: auto width on a TTY, full width when piped.

    Piped/redirected output (``|``, ``>``) gets a generous fixed width so
    tables are never truncated by Rich's 80-column non-TTY default.
    """
    import sys

    if sys.stdout.isatty():
        return console
    return Console(width=240, legacy_windows=False)
