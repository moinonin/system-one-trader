"""Reliable ``make clean-db``: stop the trader, wipe the database, rebuild, verify.

The previous implementation deleted the SQLite files with ``rm -f`` while the
trading process still held them open.  On Linux/macOS that unlinks the inode
without terminating the writer: the running trader keeps appending to the
unlinked database and a fresh database file is created under the same path,
so the operator sees "cleared" rows while the old data is still being written
somewhere.  It also never verified the result.

This module performs a checked clean:

1. Signal the active trader (persisted PID) and wait for it to exit.
2. Refuse to delete anything if the process cannot be stopped.
3. Delete the database file plus its WAL/SHM sidecars.
4. Rebuild the schema and register + activate the configured artifact.
5. Assert that trades / orders / decisions / backtests / snapshots are empty.

Usage::

    python scripts/clean_db.py [--db-path data/system1.db] [--yes]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# ``system1`` lives under ``src/``; the calibrated ``trader_s1`` package lives
# at the repository root.  Both must be importable to load an artifact.
for _path in (REPO_ROOT / "src", REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from system1.core.settings import load_settings  # noqa: E402
from system1.models.artifacts import read_manifest  # noqa: E402
from system1.persistence.database import Database, resolve_sqlite_url  # noqa: E402
from system1.persistence.repositories.config_repository import (  # noqa: E402
    ConfigRepository,
)

LOOP_KEY = "trading.loop"

# Tables that must be empty after a clean.  ``candles`` and the market
# reference tables are cache/reference data, not operator history.
MUST_BE_EMPTY = (
    "trades",
    "trade_events",
    "trade_custom_data",
    "orders",
    "order_events",
    "system1_decisions",
    "backtest_runs",
    "equity_snapshots",
)


def _pid_alive(pid: int) -> bool:
    """Return True when ``pid`` refers to a live (non-zombie) process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return not _pid_is_zombie(pid)


def _pid_is_zombie(pid: int) -> bool:
    """A reaped-but-not-waited child stays visible to ``kill(pid, 0)``.

    Treating a zombie as alive would make ``clean-db`` claim the trader could
    not be stopped when it actually exited.  Linux exposes the state through
    ``/proc``; macOS/BSD require ``ps``.
    """
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
            fields = handle.read().rsplit(")", 1)[-1].split()
        # ``state`` is the first field after the comm field; ``Z`` is zombie.
        return bool(fields) and fields[0] == "Z"
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    state = (result.stdout or "").strip()
    return state.startswith("Z")


def db_path_from_url(url: str) -> Path:
    """Resolve the configured SQLite URL to an absolute filesystem path."""
    resolved = resolve_sqlite_url(url)
    prefix = "sqlite:///"
    if not resolved.startswith(prefix):
        raise SystemExit(f"clean-db only supports SQLite URLs, got: {url}")
    raw = resolved[len(prefix) :]
    if raw == ":memory:":
        raise SystemExit("clean-db cannot operate on an in-memory database")
    return Path(raw)


def read_loop_state(database: Database) -> dict:
    try:
        with database.session() as session:
            return ConfigRepository(session).get(LOOP_KEY) or {}
    except Exception:
        return {}


def stop_trader(database: Database, timeout: float = 30.0) -> dict:
    """Stop the active trader process and wait for it to exit.

    Returns a summary dict.  ``"stopped"`` is False when the process could
    not be terminated, in which case the caller must refuse to delete the
    database.
    """
    state = read_loop_state(database)
    pid = state.get("pid")
    summary: dict = {
        "pid": pid,
        "previous_status": state.get("status"),
        "signalled": False,
        "stopped": True,
        "wait_seconds": 0.0,
        "detail": "",
    }
    if not isinstance(pid, int) or pid <= 0:
        summary["detail"] = "no persisted trader PID; nothing to stop"
        return summary
    if pid == os.getpid():
        summary["stopped"] = False
        summary["detail"] = (
            "the persisted PID is this process; refusing to delete the database "
            "from inside the running trader"
        )
        return summary
    if not _pid_alive(pid):
        summary["detail"] = f"PID {pid} is not running (already stopped)"
        return summary

    try:
        os.kill(pid, signal.SIGTERM)
        summary["signalled"] = True
    except OSError as exc:
        summary["stopped"] = False
        summary["detail"] = f"failed to signal PID {pid}: {exc}"
        return summary

    deadline = time.monotonic() + timeout
    started = time.monotonic()
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            summary["wait_seconds"] = round(time.monotonic() - started, 3)
            summary["detail"] = f"PID {pid} exited after SIGTERM"
            return summary
        time.sleep(0.25)

    # Escalate to SIGKILL only if SIGTERM was ignored.
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    kill_deadline = time.monotonic() + 5.0
    while time.monotonic() < kill_deadline:
        if not _pid_alive(pid):
            summary["wait_seconds"] = round(time.monotonic() - started, 3)
            summary["detail"] = f"PID {pid} required SIGKILL to stop"
            return summary
        time.sleep(0.25)
    summary["stopped"] = False
    summary["wait_seconds"] = round(time.monotonic() - started, 3)
    summary["detail"] = f"PID {pid} is still alive after SIGTERM and SIGKILL"
    return summary


def delete_database_files(db_path: Path) -> list[str]:
    """Delete the SQLite database and its WAL/SHM sidecars."""
    removed: list[str] = []
    for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if candidate.exists():
            candidate.unlink()
            removed.append(candidate.name)
    return removed


def rebuild_database(db_path: Path, artifact: Path) -> dict:
    """Create the schema, register the artifact, and activate it."""
    url = f"sqlite:///{db_path.as_posix()}"
    database = Database(url)
    database.create_all()
    manifest = read_manifest(artifact)
    with database.session() as session:
        from system1.persistence.repositories.model_repository import (
            ModelRepository,
        )

        repo = ModelRepository(session)
        repo.register(
            name=manifest.name,
            version=manifest.version,
            feature_version=manifest.feature_version,
            artifact_path=str(artifact),
            metrics=manifest.metrics,
        )
    # ``activate`` loads the artifact, which validates it before activation.
    from system1.models.registry import ModelRegistryService

    registry = ModelRegistryService(database)
    record = registry.activate(manifest.name, manifest.version)
    return {
        "model_name": record.name,
        "model_version": record.version,
        "status": record.status,
        "artifact_path": str(artifact),
    }


def verify_empty(database: Database) -> dict:
    """Assert that the operational history tables are empty."""
    counts = database.table_counts()
    violations = {name: counts.get(name, 0) for name in MUST_BE_EMPTY if counts.get(name, 0)}
    return {"counts": counts, "violations": violations, "ok": not violations}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stop the trader, wipe the database, rebuild and verify it."
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="SQLite database path (defaults to the configured database.url)",
    )
    parser.add_argument(
        "--artifact",
        default=None,
        help="Model artifact directory to register and activate "
        "(defaults to the configured system1.model)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the trader process to exit",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Do not prompt for confirmation",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    db_path = (
        Path(args.db_path).expanduser()
        if args.db_path
        else db_path_from_url(settings.database.url)
    )
    if not db_path.is_absolute():
        db_path = (REPO_ROOT / db_path).resolve()
    artifact = (
        Path(args.artifact).expanduser()
        if args.artifact
        else (REPO_ROOT / "models" / settings.system1.model)
    )
    if not artifact.is_absolute():
        artifact = (REPO_ROOT / artifact).resolve()
    if not (artifact / "manifest.json").is_file():
        print(f"[clean-db] ERROR: model artifact not found: {artifact}", file=sys.stderr)
        return 2

    print(f"[clean-db] database : {db_path}")
    print(f"[clean-db] artifact : {artifact}")

    url = f"sqlite:///{db_path.as_posix()}"
    database = Database(url)

    stop = stop_trader(database, timeout=args.timeout)
    print(f"[clean-db] stop     : {json.dumps(stop)}")
    if not stop["stopped"]:
        print(
            "[clean-db] ERROR: the active trader could not be stopped; "
            "refusing to delete the database while it may still be writing.",
            file=sys.stderr,
        )
        return 3

    if not args.yes:
        prompt = input("[clean-db] Delete the database and rebuild it? [y/N] ")
        if prompt.strip().lower() not in {"y", "yes"}:
            print("[clean-db] aborted")
            return 1

    removed = delete_database_files(db_path)
    print(f"[clean-db] removed  : {removed or ['nothing (database absent)']}")

    # Close every connection this process opened on the deleted file so the
    # rebuild does not inherit a stale WAL/SHM state.
    database.engine.dispose()

    model = rebuild_database(db_path, artifact)
    print(f"[clean-db] model    : {json.dumps(model)}")

    rebuilt = Database(url)
    verification = verify_empty(rebuilt)
    if not verification["ok"]:
        print(
            "[clean-db] ERROR: rebuilt database is not empty: "
            f"{json.dumps(verification['violations'])}",
            file=sys.stderr,
        )
        return 4

    print(
        "[clean-db] verified : trades=0 orders=0 decisions=0 backtests=0 snapshots=0"
    )
    print("[clean-db] OK: database rebuilt and verified empty")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
