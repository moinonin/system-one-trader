"""Architectural boundary: core may not import CLI or UI libraries."""
from __future__ import annotations

import ast
from pathlib import Path

CORE_ROOT = Path(__file__).resolve().parents[2] / "src" / "system1" / "core"
FORBIDDEN = {"typer", "rich", "fastapi", "system1.cli", "system1.api"}


def _imported_modules(source: str) -> set[str]:
    modules: set[str] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_core_does_not_import_cli_or_ui_libraries() -> None:
    violations: list[str] = []
    for path in CORE_ROOT.glob("*.py"):
        for module in _imported_modules(path.read_text()):
            root = module.split(".")[0]
            if module in FORBIDDEN or root in FORBIDDEN or module.startswith("system1.cli"):
                violations.append(f"{path.name}: {module}")
    assert violations == [], f"core imports forbidden modules: {violations}"
