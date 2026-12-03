"""Regression tests for the reliable ``make clean-db`` operation.

The original implementation deleted the SQLite files with ``rm -f`` while the
trader still had them open and never verified the result.  These tests cover
the contract of the replacement:

* the active trader is stopped and awaited before deletion,
* deletion is refused when the trader cannot be stopped,
* the database (plus WAL/SHM sidecars) is removed and rebuilt,
* the rebuilt database is verified empty and the model is active.
"""
from __future__ import annotations

import importlib.util
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MODEL_ARTIFACT = REPO_ROOT / "models" / "trader_s1_15m"


def _load_clean_db_module():
    spec = importlib.util.spec_from_file_location(
        "clean_db_under_test", SCRIPTS_DIR / "clean_db.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


clean_db = _load_clean_db_module()


def _seed_db(db_path: Path, *, pid: int | None = None, rows: int = 3) -> None:
    from system1.persistence.database import Database
    from system1.persistence.repositories.config_repository import ConfigRepository

    database = Database(f"sqlite:///{db_path.as_posix()}")
    database.create_all()
    if pid is not None:
        with database.session() as session:
            ConfigRepository(session).set(
                "trading.loop", {"pid": pid, "status": "running"}
            )
    con = sqlite3.connect(str(db_path))
    for i in range(rows):
        con.execute(
            """INSERT INTO trades (id, exchange, symbol, strategy, side, is_open,
               timeframe, entry_price, quantity, stake_amount, leverage,
               trading_mode, open_date, realized_profit, unrealized_profit, fees,
               funding_fees, created_at, updated_at)
               VALUES (?, 'bybit', 'BTC/USDT:USDT', 's1', 'long', 0, '15m', 1, 1,
               1, 1, 'paper', datetime('now'), 0, 0, 0, 0, datetime('now'),
               datetime('now'))""",
            (f"trade-{i}",),
        )
    con.commit()
    con.close()


def _count(db_path: Path, table: str) -> int:
    con = sqlite3.connect(str(db_path))
    try:
        return int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
    finally:
        con.close()


def _spawn_term_responsive_process() -> subprocess.Popen:
    code = (
        "import signal,time\n"
        "def handler(signum, frame): raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, handler)\n"
        "time.sleep(120)\n"
    )
    return subprocess.Popen([sys.executable, "-c", code])


def test_clean_db_stops_trader_and_clears_trades(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "clean.db"
    proc = _spawn_term_responsive_process()
    try:
        _seed_db(db_path, pid=proc.pid)
        assert _count(db_path, "trades") == 3

        result = clean_db.main(
            [
                "--db-path",
                str(db_path),
                "--artifact",
                str(MODEL_ARTIFACT),
                "--yes",
            ]
        )
        captured = capsys.readouterr().out
        assert result == 0
        # The trader was actually signalled and awaited.
        assert proc.poll() is not None or not clean_db._pid_alive(proc.pid)
        # The old rows are gone and the schema is rebuilt.
        assert _count(db_path, "trades") == 0
        assert _count(db_path, "orders") == 0
        assert _count(db_path, "system1_decisions") == 0
        # The stale sidecars were deleted as part of the clean.  SQLite may
        # recreate them for the rebuilt database because the platform runs in
        # WAL mode, so assert the *removal* happened rather than final absence.
        assert "clean.db" in captured
        assert "clean.db-wal" in captured
        assert "clean.db-shm" in captured
    finally:
        if proc.poll() is None:  # pragma: no cover - defensive cleanup
            proc.kill()
            proc.wait(timeout=10)


def test_clean_db_registers_and_activates_the_model(tmp_path: Path) -> None:
    db_path = tmp_path / "model.db"
    _seed_db(db_path)
    assert clean_db.main(
        ["--db-path", str(db_path), "--artifact", str(MODEL_ARTIFACT), "--yes"]
    ) == 0

    from system1.persistence.database import Database
    from system1.persistence.repositories.model_repository import ModelRepository

    database = Database(f"sqlite:///{db_path.as_posix()}")
    with database.session() as session:
        record = ModelRepository(session).active()
    assert record is not None
    assert record.status == "active"
    assert Path(record.artifact_path).resolve() == MODEL_ARTIFACT.resolve()


def test_clean_db_refuses_to_delete_when_trader_cannot_be_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "busy.db"
    _seed_db(db_path, pid=4242)
    assert _count(db_path, "trades") == 3

    monkeypatch.setattr(clean_db, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(clean_db.os, "kill", lambda pid, sig: None)

    result = clean_db.main(
        [
            "--db-path",
            str(db_path),
            "--artifact",
            str(MODEL_ARTIFACT),
            "--yes",
            "--timeout",
            "1",
        ]
    )
    assert result == 3
    # The database must be untouched: the old rows must still be there.
    assert _count(db_path, "trades") == 3


def test_clean_db_verification_detects_residual_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "residual.db"
    _seed_db(db_path)
    database = clean_db.Database(f"sqlite:///{db_path.as_posix()}")

    con = sqlite3.connect(str(db_path))
    con.execute(
        """INSERT INTO system1_decisions (id, symbol, timeframe, decision_type,
           action, confidence, probability_profitable, expected_return,
           estimated_risk, recommended_stake, recommended_leverage, model_name,
           model_version, feature_version, reason_codes, action_probabilities,
           inference_latency_ms, trading_mode, timestamp)
           VALUES ('d1', 'BTC/USDT:USDT', '15m', 'entry', 'DO_NOTHING', 0.1, 0.1,
           0, 0, 0, 1, 'm', '1', '1', '[]', '{}', 1.0, 'paper',
           datetime('now'))"""
    )
    con.commit()
    con.close()

    verification = clean_db.verify_empty(database)
    assert verification["ok"] is False
    assert "system1_decisions" in verification["violations"]


def test_clean_db_deletes_wal_and_shm_sidecars(tmp_path: Path) -> None:
    db_path = tmp_path / "sidecars.db"
    _seed_db(db_path)
    Path(f"{db_path}-wal").write_bytes(b"wal")
    Path(f"{db_path}-shm").write_bytes(b"shm")

    removed = clean_db.delete_database_files(db_path)
    assert set(removed) == {"sidecars.db", "sidecars.db-wal", "sidecars.db-shm"}
    assert not db_path.exists()
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_makefile_clean_db_target_uses_the_verified_script() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text()
    assert "scripts/clean_db.py" in makefile
    # The old unchecked `rm -f` implementation must be gone.
    assert 'rm -f "$(DB_PATH)"' not in makefile


def test_order_cli_tests_are_isolated_from_the_real_database() -> None:
    """The order CLI tests must not write into the operator's database."""
    source = (REPO_ROOT / "tests" / "cli" / "test_orders.py").read_text()
    assert "SYSTEM1_DATABASE__URL" in source
    assert "tmp_path" in source
