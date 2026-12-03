# Implementation Spec: Unified CLI Output Renderer

## Objective

Replace raw JSON terminal output across the `system1` CLI with clean, readable terminal tables using **Python Rich**.

Implement this as a centralized, reusable output-rendering layer. Preserve all existing command behaviour, business logic, data structures, and JSON output capabilities.

## 1. Dependencies

- Add `rich` to the project's existing dependency management (`pyproject.toml` or equivalent).
- Do not introduce additional CLI frameworks or unnecessary dependencies.

## 2. Architecture

Create a reusable rendering module under the existing CLI package.

Suggested structure:

```text
src/system1/cli/
├── output.py
├── table.py
└── formatters.py
```

Adapt to the existing project structure rather than duplicating existing functionality.

### Responsibilities

- `output.py`: Central output dispatcher.
- `table.py`: Rich-based terminal table rendering.
- `formatters.py`: Reusable formatting for numbers, currencies, percentages, timestamps, statuses, and trading metrics.

## 3. Output Interface

Implement a common interface:

```python
render(data, output_format="table")
```

Support:

| Format | Behaviour |
|---|---|
| `table` | Human-readable Rich terminal output (default) |
| `json` | Existing JSON representation, preserving machine readability |
| `csv` | Export tabular records as CSV |

Allow output format selection through the existing CLI conventions. If no convention exists, introduce a consistent `--format table|json|csv` option and retain compatibility with existing commands.

## 4. Table Rendering Requirements

Use Rich tables with:

- Clean headers and sensible column alignment.
- Consistent numeric precision and thousands separators.
- Green for positive P&L and red for negative P&L.
- Green for long/open states and red for short states where appropriate.
- Readable timestamps.
- Sensible column selection: do not display UUIDs, internal metadata, or excessively long fields by default.
- Terminal-width awareness and sensible truncation.
- Empty-state messages when there are no records.
- Summary information where useful, such as record counts and aggregate P&L.

For the existing `trade list` output, display at minimum:

`Symbol | Side | Status | Entry | Exit | Quantity | Stake | Realized P&L | Fees | Timeframe | Exit Reason`

Keep the renderer adaptable to future commands, including positions, orders, backtests, performance reports, and account summaries.

## 5. CLI Integration

Update the existing CLI commands to use the centralized renderer instead of printing raw JSON directly.

Example:

```bash
make trade-list
```

Default output: formatted terminal table.

```bash
make trade-list -- --format json
```

Machine-readable JSON output.

```bash
make trade-list -- --format csv
```

CSV output.

Adapt argument forwarding to the actual Makefile and CLI implementation. Do not break existing Make targets.

## 6. Engineering Constraints

- Inspect the existing CLI architecture before modifying files.
- Reuse existing command handlers and data structures.
- Do not modify trading logic, database models, API contracts, or execution workflows.
- Do not rename existing commands or functions unnecessarily.
- Avoid duplicate formatting implementations.
- Preserve Decimal precision internally; convert only for display.
- JSON output must remain valid JSON without Rich styling or decorative terminal output.
- CSV must use stable headers and correctly handle nested or missing values.
- Keep stdout clean for machine-readable output; diagnostics belong on stderr.

## 7. Tests and Acceptance Criteria

Implement automated tests covering:

1. Trade-list table rendering.
2. Positive and negative P&L formatting.
3. Long/short and open/closed status formatting.
4. Empty result sets.
5. JSON backward compatibility.
6. CSV generation.
7. Missing and optional fields.
8. Decimal precision.
9. CLI argument handling and Makefile integration.

Run the existing test suite and all relevant new tests.

## Definition of Done

- `make trade-list` displays a readable terminal table.
- JSON and CSV output modes work.
- Existing commands and trading functionality remain unchanged.
- Rendering logic is centralized and reusable.
- Tests pass.
- Dependencies and documentation are updated.

**Execution instruction:** Inspect, implement, test, and deliver. Make reasonable engineering decisions independently. Do not ask for approval on routine implementation details, do not introduce unnecessary abstractions, and do not rewrite unrelated code. Report changed files, implementation decisions, test results, and any remaining limitations.
