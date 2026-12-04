"""Backtest service (Spec §9)."""
from __future__ import annotations

import random
import uuid
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from system1.backtesting import BacktestConfig, BacktestEngine
from system1.backtesting.engine import BacktestMetrics
from system1.core.settings import load_settings
from system1.market_data.candles import CandleService
from system1.market_data.downloader import parse_timestamp
from system1.market_data.storage import build_store
from system1.models import System1Model
from system1.persistence.database import build_database
from system1.persistence.repositories.analytics_repository import BacktestRepository
from system1.persistence.repositories.config_repository import ConfigRepository
from system1.risk import RiskLimits

RUN_KEY = "backtest.run"

# Sprint 20 Tier B: every forecast is an in-sample replay of historical
# candles with the current model and cost model. It must never be presented
# as a held-out or guaranteed result.
FORECAST_CAVEAT = (
    "In-sample replay of historical candles with the current model and cost "
    "model. No held-out split; past performance does not guarantee future "
    "results. CI is a bootstrap over the replayed trade PnLs."
)


def _metrics_dict(metrics: BacktestMetrics) -> dict[str, Any]:
    payload = asdict(metrics)
    for key, value in payload.items():
        if isinstance(value, Decimal):
            payload[key] = str(value)
    return payload


def _run_key(run_id: str) -> str:
    return f"{RUN_KEY}.{run_id}"


class BacktestService:
    def __init__(self, database=None) -> None:
        self.settings = load_settings()
        self.database = database or build_database()
        self.database.create_all()

    def _store(self) -> CandleService:
        return CandleService(build_store(self.database))

    def run(
        self,
        *,
        model: System1Model,
        symbol: str,
        timeframe: str,
        start: str,
        end: str,
        stake: Decimal,
        leverage: Decimal,
        exchange: str = "bybit",
        run_id: str | None = None,
    ) -> dict:
        risk = RiskLimits(**self.settings.risk.model_dump())
        config = BacktestConfig(
            model_name=model.name,
            model_version=model.version,
            symbol=symbol,
            timeframe=timeframe,
            start_ms=parse_timestamp(start),
            end_ms=parse_timestamp(end, end=True),
            stake=Decimal(str(stake)),
            leverage=Decimal(str(leverage)),
            initial_balance=Decimal(str(self.settings.paper.starting_balance)),
            taker_fee=Decimal(str(self.settings.paper.taker_fee)),
            slippage_bps=Decimal(str(self.settings.paper.slippage_bps)),
            exchange=exchange,
            risk=risk,
            confidence_threshold=float(self.settings.system1.confidence_threshold),
        )
        engine = BacktestEngine(model, self._store(), config=config, risk_limits=risk)
        metrics = engine.run()
        run_id = run_id or str(uuid.uuid4())
        payload = {
            "run_id": run_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "exchange": exchange,
            "start": start,
            "end": end,
            "stake": str(stake),
            "leverage": str(leverage),
            "model": model.name,
            "model_version": model.version,
            "metrics": _metrics_dict(metrics),
            "trades": [
                {
                    key: (str(value) if isinstance(value, Decimal) else value)
                    for key, value in trade.items()
                }
                for trade in engine.state.trades
            ],
            "equity_curve": [
                [ts, str(equity)] for ts, equity in engine.state.equity_curve
            ],
        }
        with self.database.session() as session:
            ConfigRepository(session).set(_run_key(run_id), payload)
            BacktestRepository(session).save_run(
                run_id=run_id,
                model_name=model.name,
                model_version=model.version,
                symbol=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                config={
                    "exchange": exchange,
                    "stake": str(stake),
                    "leverage": str(leverage),
                    "initial_balance": str(self.settings.paper.starting_balance),
                    "taker_fee": str(self.settings.paper.taker_fee),
                    "slippage_bps": str(self.settings.paper.slippage_bps),
                    "confidence_threshold": float(self.settings.system1.confidence_threshold),
                    "risk": risk.model_dump(mode="json"),
                },
                metrics=payload["metrics"],
                status="completed",
            )
        return payload

    def matrix(
        self,
        *,
        model: System1Model,
        symbol: str,
        timeframes: list[str],
        start: str,
        end: str,
        stake: Decimal,
        leverage: Decimal,
        exchange: str = "bybit",
    ) -> dict:
        runs = []
        for timeframe in timeframes:
            try:
                runs.append(
                    self.run(
                        model=model,
                        symbol=symbol,
                        timeframe=timeframe,
                        start=start,
                        end=end,
                        stake=stake,
                        leverage=leverage,
                        exchange=exchange,
                    )
                )
            except Exception as exc:  # keep the matrix going on a bad timeframe
                runs.append(
                    {
                        "timeframe": timeframe,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        return {"runs": runs, "count": len(runs)}

    def forecast(
        self,
        *,
        model: System1Model,
        symbols: list[str],
        timeframe: str,
        start: str,
        end: str,
        stake: Decimal,
        leverage: Decimal,
        exchange: str = "bybit",
        funding_rate: Decimal = Decimal("0"),
        bootstrap: int = 1000,
        seed: int = 42,
        report_path: str | None = None,
    ) -> dict:
        """Tier B (Sprint 20): multi-symbol in-sample forecast.

        Replays historical candles through the model with the live loop's
        gates, then reports net PnL with a bootstrap CI, cost breakdown, and
        the in-sample caveat. Not a held-out result — see FORECAST_CAVEAT.
        """
        risk = RiskLimits(**self.settings.risk.model_dump())
        config = BacktestConfig(
            model_name=model.name,
            model_version=model.version,
            symbol=symbols[0],
            timeframe=timeframe,
            start_ms=parse_timestamp(start),
            end_ms=parse_timestamp(end, end=True),
            stake=Decimal(str(stake)),
            leverage=Decimal(str(leverage)),
            initial_balance=Decimal(str(self.settings.paper.starting_balance)),
            taker_fee=Decimal(str(self.settings.paper.taker_fee)),
            slippage_bps=Decimal(str(self.settings.paper.slippage_bps)),
            funding_rate=Decimal(str(funding_rate)),
            exchange=exchange,
            risk=risk,
            confidence_threshold=float(self.settings.system1.confidence_threshold),
        )
        engine = BacktestEngine(model, self._store(), config=config, risk_limits=risk)
        metrics = engine.run_portfolio(symbols)

        pnls = [float(t["net_pnl"]) for t in engine.state.trades]
        rng = random.Random(seed)
        totals: list[float] = []
        if pnls:
            for _ in range(max(1, bootstrap)):
                totals.append(sum(rng.choice(pnls) for _ in pnls))
            totals.sort()
            ci_low = totals[int(0.05 * len(totals))]
            ci_high = totals[min(len(totals) - 1, int(0.95 * len(totals)))]
            ci_median = totals[len(totals) // 2]
        else:
            ci_low = ci_high = ci_median = 0.0

        slippage_cost = sum(
            float(t["entry_price"] * t["quantity"]) * float(config.slippage_bps) / 10000.0
            for t in engine.state.trades
        )
        payload: dict[str, Any] = {
            "symbols": symbols,
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "stake": str(stake),
            "leverage": str(leverage),
            "metrics": _metrics_dict(metrics),
            "forecast": {
                "net_profit": str(metrics.net_profit),
                "ci_low": round(ci_low, 4),
                "ci_median": round(ci_median, 4),
                "ci_high": round(ci_high, 4),
                "bootstrap_samples": max(1, bootstrap),
                "seed": seed,
            },
            "costs": {
                "total_fees": str(metrics.total_fees),
                "total_funding": str(metrics.total_funding),
                "slippage_bps": str(config.slippage_bps),
                "slippage_note": "embedded in fill prices; estimated notional impact shown",
                "slippage_estimated": round(slippage_cost, 4),
            },
            "caveat": FORECAST_CAVEAT,
            "trades": [
                {
                    key: (str(value) if isinstance(value, Decimal) else value)
                    for key, value in trade.items()
                }
                for trade in engine.state.trades
            ],
        }
        if report_path:
            lines = [
                f"# Forecast: {', '.join(symbols)} ({timeframe})",
                "",
                f"- Period: {start} -> {end}",
                f"- Trades: {metrics.total_trades} | Win rate: {metrics.win_rate:.2%}",
                f"- Net profit: {metrics.net_profit}",
                f"- Bootstrap 90% CI: [{ci_low:,.4f}, {ci_high:,.4f}] (median {ci_median:,.4f})",
                f"- Costs: fees {metrics.total_fees}, funding {metrics.total_funding}, "
                f"slippage ~{slippage_cost:,.4f} at {config.slippage_bps} bps",
                "",
                f"> {FORECAST_CAVEAT}",
                "",
            ]
            Path(report_path).write_text("\n".join(lines), encoding="utf-8")
            payload["report_path"] = report_path
        return payload

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List persisted backtest runs (newest first)."""
        with self.database.session() as session:
            records = BacktestRepository(session).list_runs(limit=limit)
            return [
                {
                    "run_id": record.id,
                    "model": f"{record.model_name}:{record.model_version}",
                    "symbol": record.symbol,
                    "timeframe": record.timeframe,
                    "start": record.start,
                    "end": record.end,
                    "status": record.status,
                    "created_at": record.created_at.isoformat() if record.created_at else None,
                }
                for record in records
            ]

    def _load(self, run_id: str) -> dict | None:
        with self.database.session() as session:
            payload = ConfigRepository(session).get(_run_key(run_id))
            if payload is not None:
                return payload
            record = BacktestRepository(session).get(run_id)
            if record is None:
                return None
            return {
                "run_id": record.id,
                "symbol": record.symbol,
                "timeframe": record.timeframe,
                "start": record.start,
                "end": record.end,
                "model": record.model_name,
                "model_version": record.model_version,
                "metrics": dict(record.metrics or {}),
            }

    def compare(self, run_a: str, run_b: str) -> dict:
        left, right = self._load(run_a), self._load(run_b)
        if left is None or right is None:
            missing = run_a if left is None else run_b
            return {"error": f"backtest run {missing} not found"}
        left_metrics, right_metrics = left.get("metrics", {}), right.get("metrics", {})
        delta: dict[str, float] = {}
        for key in set(left_metrics) & set(right_metrics):
            try:
                delta[key] = float(right_metrics[key]) - float(left_metrics[key])
            except (TypeError, ValueError):
                continue
        return {
            "run_a": {"run_id": run_a, "metrics": left_metrics},
            "run_b": {"run_id": run_b, "metrics": right_metrics},
            "delta": delta,
        }

    def report(self, run_id: str, format: str = "json") -> dict:
        run = self._load(run_id)
        if run is None:
            return {"error": f"backtest run {run_id} not found"}
        if format.lower() == "markdown":
            metrics = run.get("metrics", {})
            lines = [
                f"# Backtest {run_id}",
                "",
                f"- Symbol: {run.get('symbol')} {run.get('timeframe')}",
                f"- Period: {run.get('start')} -> {run.get('end')}",
                f"- Trades: {metrics.get('total_trades')}",
                f"- Net profit: {metrics.get('net_profit')}",
                f"- Win rate: {metrics.get('win_rate')}",
                f"- Profit factor: {metrics.get('profit_factor')}",
                f"- Max drawdown %: {metrics.get('max_drawdown_pct')}",
                f"- Sharpe: {metrics.get('sharpe')}",
            ]
            return {"run_id": run_id, "format": "markdown", "report": "\n".join(lines)}
        return {"run_id": run_id, "format": format, "report": run}


__all__ = ["BacktestService"]
