# System 1 Trader — Operational Makefile
# Override any variable inline, e.g.:
#   make trade-start SYMBOLS="BTC/USDT:USDT,ETH/USDT:USDT" STAKE=200 REPORT_INTERVAL=15

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,$(if $(wildcard venv/bin/python),venv/bin/python,python3))
# Environment profile (config/<name>.yaml). This repo now defaults to the
# Hyperliquid exchange profile; switch back with `make ... ENVIRONMENT=development`.
ENVIRONMENT ?= hyperliquid
S1 := SYSTEM1_ENVIRONMENT=$(ENVIRONMENT) PYTHONPATH=src $(PYTHON) -u -m system1

MODE ?= paper
TESTNET ?= false
SYMBOLS ?=
SYMBOL ?= BTC/USDC:USDC
TIMEFRAMES ?=
STAKE ?=
LEVERAGE ?= 1
POLL_INTERVAL ?= 5
REPORT_INTERVAL ?= 30
LIMIT ?= 20
FORMAT ?=
DB_PATH ?= data/system1.db
ARCHIVE_DIR ?= data/archives
MODEL_NAME ?= trader-s1
MODEL_VERSION ?= 1.0.0
MODEL_ARTIFACT ?= models/trader_s1_15m

.PHONY: help status config-show config-validate \
        trade-start trade-status trade-stop trade-list trade-open trade-decisions \
        init-db archive-db clean-db \
        pnl pnl-watch calibrate infer experiment-sweep test

help:
	@echo "System 1 Trader targets (S1=$(S1)):"
	@echo "  Environment: $(ENVIRONMENT) (override with ENVIRONMENT=development|production|hyperliquid)"
	@echo "  make trade-start      Start paper/live trading loop (SYMBOLS/TIMEFRAMES default to config/default.yaml; STAKE, LEVERAGE, POLL_INTERVAL, REPORT_INTERVAL override)"
	@echo "  make trade-status     Show trading loop heartbeat & counters"
	@echo "  make trade-list       List all recorded trades (FORMAT=table|json|csv)"
	@echo "  make trade-open       List open trades only"
	@echo "  make trade-decisions  Show recent System 1 decisions (SYMBOL, LIMIT)"
	@echo "  make trade-stop       Stop trading loop"
	@echo "  make status           Show operational dashboard"
	@echo "  make config-show      Print resolved configuration (secrets redacted)"
	@echo "  make config-validate  Validate configuration"
	@echo "  make pnl              Snapshot unrealized PnL of open trades"
	@echo "  make pnl-watch        Watch open trades PnL every REPORT_INTERVAL seconds"
	@echo "  make init-db          Create SQLite schema and activate $(MODEL_ARTIFACT)"
	@echo "  make archive-db       WAL-safe snapshot of $(DB_PATH) into $(ARCHIVE_DIR)/"
	@echo "  make clean-db         Stop the trader, remove $(DB_PATH)* (incl. WAL/SHM), rebuild schema + activate $(MODEL_ARTIFACT), and verify it is empty"
	@echo "  make calibrate        Rebuild and calibrate trader_s1_15m artifact"
	@echo "  make infer            Run offline inference smoke check"
	@echo "  make test             Run pytest suite"

status:
	$(S1) status

config-show:
	$(S1) config show

config-validate:
	$(S1) config validate

trade-start:
	SYSTEM1_EXCHANGE__TESTNET=$(TESTNET) $(S1) trade start \
		--mode "$(MODE)" \
		--symbols "$(SYMBOLS)" \
		--timeframes "$(TIMEFRAMES)" \
		$(if $(STAKE),--stake "$(STAKE)",) \
		--leverage "$(LEVERAGE)" \
		--poll-interval "$(POLL_INTERVAL)" \
		--report-interval "$(REPORT_INTERVAL)"

trade-status:
	$(S1) trade status $(if $(FORMAT),--format "$(FORMAT)",)

trade-stop:
	$(S1) trade stop

trade-list:
	$(S1) trade list $(if $(FORMAT),--format "$(FORMAT)",)

trade-open:
	$(S1) trade list --open $(if $(FORMAT),--format "$(FORMAT)",)

trade-decisions:
	$(S1) trade decisions --symbol "$(SYMBOL)" --limit "$(LIMIT)" $(if $(FORMAT),--format "$(FORMAT)",)

pnl:
	$(PYTHON) -u scripts/check_open_profit.py

pnl-watch:
	$(PYTHON) -u scripts/check_open_profit.py --watch "$(REPORT_INTERVAL)"

init-db:
	$(S1) db init
	PYTHONPATH=src $(PYTHON) -u -c "import sqlite3; con=sqlite3.connect('$(DB_PATH)'); con.execute(\"INSERT OR REPLACE INTO model_registry (name, version, feature_version, status, artifact_path, metrics, trained_at, activated_at) VALUES ('$(MODEL_NAME)', '$(MODEL_VERSION)', '1.0.0', 'active', '$(MODEL_ARTIFACT)', '{}', datetime('now'), datetime('now'))\"); con.commit(); con.close()"
	$(S1) db status

archive-db:
	@$(PYTHON) -u -c "import sqlite3; from datetime import datetime, timezone; from pathlib import Path; src=Path('$(DB_PATH)'); assert src.is_file(), f'DB not found: {src}'; dst_dir=Path('$(ARCHIVE_DIR)'); dst_dir.mkdir(parents=True, exist_ok=True); ts=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'); dst=dst_dir / f'{src.stem}_{ts}{src.suffix}'; s=sqlite3.connect(str(src)); d=sqlite3.connect(str(dst)); s.backup(d); d.close(); s.close(); print(f'Archived {src} -> {dst} ({dst.stat().st_size} bytes)')"

clean-db:
	@$(PYTHON) -u scripts/clean_db.py --db-path "$(DB_PATH)" --artifact "$(MODEL_ARTIFACT)" --yes

calibrate:
	$(PYTHON) -u scripts/build_and_calibrate_s1.py --timeframe 15

infer:
	$(PYTHON) -u scripts/infer_demo.py --offline

experiment-sweep:
	$(PYTHON) -u scripts/experiment_tf_threshold_sweep.py

test:
	$(PYTHON) -m pytest -q
