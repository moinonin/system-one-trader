"""Trading service (Spec §21 Phase 6, 7)."""
from __future__ import annotations

import os
import signal
from decimal import Decimal
from typing import Any

from system1.core.exceptions import ConfigurationError
from system1.core.settings import load_settings
from system1.trading import PaperTradingLoop, TradingConfig
from system1.models import ModelUnavailable, System1Model
from system1.exchange.base import ExchangeAdapter
from system1.core.events import EventBus
from system1.risk import RiskLimits
from system1.persistence.database import Database, build_database
from system1.persistence.repositories.config_repository import ConfigRepository

LOOP_KEY = "trading.loop"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class TradingService:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or build_database()
        self.database.create_all()
        self._loop: PaperTradingLoop | None = None
        self._live_mode = False

    def _persist(self, payload: dict[str, Any]) -> None:
        with self.database.session() as session:
            ConfigRepository(session).set(LOOP_KEY, payload)

    def _persisted(self) -> dict[str, Any] | None:
        with self.database.session() as session:
            return ConfigRepository(session).get(LOOP_KEY)

    def start(
        self,
        *,
        model: System1Model | None,
        adapter: ExchangeAdapter | None,
        symbols: list[str],
        timeframes: list[str],
        stake: Decimal,
        leverage: Decimal,
        mode: str = "paper",
        confirm_live: bool = False,
        confirm_phrase: str = "",
        poll_interval_seconds: float = 5.0,
        report_interval_seconds: float = 30.0,
    ) -> dict:
        if mode == "live":
            # Live mode authorization checks
            if not confirm_live:
                return {
                    "status": "rejected",
                    "error": "Live mode requires --confirm-live flag",
                    "help": "Run: s1 trade start --mode live --confirm-live --confirm-phrase 'ENABLE LIVE TRADING'",
                }
            if confirm_phrase != "ENABLE LIVE TRADING":
                return {
                    "status": "rejected",
                    "error": "Invalid confirmation phrase. Must be exactly: ENABLE LIVE TRADING",
                }
            if model is None:
                return {"status": "rejected", "error": "No active System 1 model"}
            if adapter is None:
                return {"status": "rejected", "error": "Exchange adapter required for live mode"}
            
            # Check credentials (hyperliquid signs with wallet credentials)
            settings = load_settings()
            if not settings.exchange.live_credentials_present:
                return {
                    "status": "rejected",
                    "error": (
                        "Live mode requires exchange API credentials "
                        "(SYSTEM1_EXCHANGE__API_KEY and SYSTEM1_EXCHANGE__API_SECRET, or "
                        "SYSTEM1_EXCHANGE__WALLET_ADDRESS and SYSTEM1_EXCHANGE__PRIVATE_KEY "
                        "for hyperliquid)"
                    ),
                }
            
            # Check risk profile is configured
            if not settings.risk.enable_kill_switch:
                return {"status": "rejected", "error": "Live mode requires risk management (enable kill_switch in config)"}
            
            self._live_mode = True

        try:
            if model is None:
                raise ModelUnavailable("no active model")
            if adapter is None:
                raise ConfigurationError(
                    "exchange adapter required; connect to the exchange before starting"
                )

            settings = load_settings()
            config = TradingConfig(
                mode=mode,
                symbols=symbols,
                timeframes=timeframes,
                stake=Decimal(str(stake)),
                leverage=Decimal(str(leverage)),
                exchange=settings.exchange.name,
                starting_balance=Decimal(str(settings.paper.starting_balance)),
                taker_fee=Decimal(str(settings.paper.taker_fee)),
                slippage_bps=Decimal(str(settings.paper.slippage_bps)),
                poll_interval_seconds=float(poll_interval_seconds),
                report_interval_seconds=float(report_interval_seconds),
                inference_timeout_ms=int(settings.system1.inference_timeout_ms),
                max_entries_per_bar=int(settings.trading.max_entries_per_bar),
                min_position_eval_minutes=float(settings.trading.min_position_eval_minutes),
                position_exit_confirmations=int(settings.trading.position_exit_confirmations),
                auto_calibration_enabled=bool(settings.calibration.enabled),
                auto_calibration_overlay_ttl_s=float(
                    settings.calibration.overlay_ttl_minutes * 60
                ),
                auto_calibration_cooldown_s=float(
                    settings.calibration.overlay_cooldown_minutes * 60
                ),
                auto_rebuild_artifact=bool(settings.calibration.rebuild_artifact),
                auto_rebuild_cooldown_s=float(
                    settings.calibration.rebuild_cooldown_minutes * 60
                ),
                auto_rebuild_min_new_observations=int(
                    settings.calibration.rebuild_min_new_observations
                ),
                auto_rebuild_timeout_s=float(
                    settings.calibration.rebuild_timeout_seconds
                ),
                auto_rebuild_model_dir=f"models/{settings.system1.model}",
            )
            self._loop = PaperTradingLoop(
                model=model,
                adapter=adapter,
                bus=EventBus(),
                config=config,
                risk_limits=RiskLimits(**settings.risk.model_dump()),
                database=self.database,
                confidence_threshold=float(settings.system1.confidence_threshold),
            )
            self._persist(self._loop.status() | {"status": "starting"})
            return {"status": "started", "mode": mode, "live_mode": self._live_mode}
        except ModelUnavailable as e:
            return {"status": "rejected", "error": str(e)}
        except ConfigurationError as e:
            return {"status": "rejected", "error": str(e)}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def run(self) -> dict:
        """Run the configured loop until it is stopped or interrupted."""
        if self._loop is None:
            return {"status": "rejected", "error": "trading loop is not configured"}
        try:
            await self._loop.run()
        finally:
            payload = self._loop.status() | {"status": "stopped"}
            self._persist(payload)
        return self._loop.status()

    def stop(self) -> dict:
        """Stop the active loop, signalling another process when necessary."""
        if self._loop is not None:
            self._loop._running = False
        persisted = self._persisted() or {}
        pid = persisted.get("pid")
        if isinstance(pid, int) and pid != os.getpid() and _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
                return {
                    "status": "stop_requested",
                    "pid": pid,
                    "signal": "SIGTERM",
                }
            except OSError as exc:
                return {"status": "error", "error": f"failed to signal pid {pid}: {exc}"}
        self._live_mode = False
        stopped = persisted | {"status": "stopped"}
        if persisted:
            self._persist(stopped)
        return {"status": "stopped", "pid": pid} if pid else {"status": "stopped"}

    def status(self) -> dict:
        if self._loop is not None:
            return self._loop.status()
        persisted = self._persisted()
        if not persisted:
            return {"status": "stopped", "mode": "live" if self._live_mode else "paper"}
        pid = persisted.get("pid")
        if isinstance(pid, int) and not _pid_alive(pid):
            # The process died (crash or kill -9) without a clean shutdown.
            stale = persisted | {"status": "stopped", "stale": True}
            self._persist(stale)
            return stale
        return persisted


__all__ = ["TradingService"]