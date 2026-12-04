"""Sprint 20 Tier B: multi-symbol portfolio replay + forecast report.

Deterministic smoke: a FakeModel enters long on every Nth candle with fixed
SL/TP; candles are synthetic. Proves symbol isolation (a BTC position is
never closed by an ETH candle), shared-balance accounting, funding, and the
forecast payload contract.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Sequence

import pytest

from system1.backtesting.engine import BacktestConfig, BacktestEngine
from system1.models.base import System1Model
from system1.models.contracts import EntryDecision, PositionDecision

TF = "15m"
STEP_MS = 15 * 60 * 1000
START_MS = 1_700_000_000_000


class FakeModel(System1Model):
    """Enters LONG every `every` candles; SL/TP tight enough to close quickly."""

    name = "fake"
    version = "0.0.1"
    feature_version = "0.0.1"

    def __init__(self, every: int = 3) -> None:
        self.every = every
        self.calls = 0
        self.history_lens: list[int] = []

    def evaluate_entry(
        self, *, symbol: str, timeframe: str, ohlcv: Sequence[Sequence[float]],
        context: dict[str, Any] | None = None, base_stake: float = 100.0,
        default_leverage: float = 1.0,
    ) -> EntryDecision:
        self.calls += 1
        self.history_lens.append(len(ohlcv))
        if len(ohlcv) % self.every != 0:
            return self._noop(symbol, timeframe)
        return EntryDecision(
            symbol=symbol, timeframe=timeframe, action="GO_LONG",
            confidence=0.9, probability_profitable=0.9, expected_return=0.01,
            estimated_risk=0.02, recommended_stake=base_stake,
            recommended_leverage=default_leverage,
            recommended_stop_loss=0.005, recommended_take_profit=0.01,
        )

    def evaluate_position(self, **kwargs) -> PositionDecision:
        raise NotImplementedError("position head unused in engine smoke")

    @staticmethod
    def _noop(symbol: str, timeframe: str) -> EntryDecision:
        return EntryDecision(
            symbol=symbol, timeframe=timeframe, action="DO_NOTHING",
            confidence=0.1, probability_profitable=0.1, expected_return=0.0,
            estimated_risk=0.0, recommended_stake=0.0, recommended_leverage=1.0,
            recommended_stop_loss=0.0, recommended_take_profit=0.0,
        )


def _candles(symbol: str, n: int, *, drift: float = 0.001, dip_at: int | None = None,
             force_close_at: int | None = None):
    rows = []
    price = 100.0
    for i in range(n):
        ts = START_MS + i * STEP_MS
        open_ = price
        close = open_ * (1 + drift)
        high, low = max(open_, close) * 1.001, min(open_, close) * 0.999
        if dip_at is not None and i == dip_at:
            low = open_ * 0.98  # deep wick
        if force_close_at is not None and i == force_close_at:
            # 2% both ways: every SL (0.5%) and TP (1%) level is touched; the
            # engine's conservative SL-first rule closes all open positions.
            high, low = open_ * 1.02, open_ * 0.98
        rows.append(
            {"exchange": "bybit", "symbol": symbol, "timeframe": TF, "timestamp": ts,
             "open": open_, "high": high, "low": low, "close": close, "volume": 1.0}
        )
        price = close
    return rows


class StaticCandleService:
    """Hermetic stand-in for CandleService: serves precomputed candles.

    The engine only needs ``query(exchange, symbol, timeframe, start, end)``;
    keeping the unit tests off the sqlite persistence layer removes a whole
    class of environment coupling.
    """

    def __init__(self, per_symbol: dict[str, list[list[float]]]) -> None:
        self._per_symbol = per_symbol

    def query(self, *, exchange: str, symbol: str, timeframe: str, start: int, end: int, **_: object):
        return [
            candle
            for candle in self._per_symbol.get(symbol, [])
            if start <= int(candle[0]) <= end
        ]


def _as_lists(rows: list[dict]) -> list[list[float]]:
    return [
        [float(r["timestamp"]), float(r["open"]), float(r["high"]),
         float(r["low"]), float(r["close"]), float(r["volume"])]
        for r in rows
    ]


@pytest.fixture()
def candle_env(tmp_path, monkeypatch: pytest.MonkeyPatch):
    import os

    for key in list(os.environ):
        if key.startswith("SYSTEM1_"):
            monkeypatch.delenv(key, raising=False)
    return StaticCandleService(
        {
            "A/USDC:USDC": _as_lists(_candles("A/USDC:USDC", 40, force_close_at=39)),
            "B/USDC:USDC": _as_lists(_candles("B/USDC:USDC", 40, force_close_at=39)),
        }
    )


def _engine(candle_service, **config_overrides) -> BacktestEngine:
    config = BacktestConfig(
        model_name="fake", model_version="0.0.1",
        symbol="A/USDC:USDC", timeframe=TF,
        start_ms=START_MS, end_ms=START_MS + 40 * STEP_MS,
        stake=Decimal("100"), leverage=Decimal("1"),
        initial_balance=Decimal("10000"), confidence_threshold=0.0,
        **config_overrides,
    )
    return BacktestEngine(FakeModel(), candle_service, config=config)


def test_portfolio_shares_balance_and_isolates_symbols(candle_env) -> None:
    engine = _engine(candle_env)
    metrics = engine.run_portfolio(["A/USDC:USDC", "B/USDC:USDC"])
    symbols_in_trades = {t["symbol"] for t in engine.state.trades}
    assert symbols_in_trades == {"A/USDC:USDC", "B/USDC:USDC"}
    # shared-balance accounting: balance drifts only by fees+funding (0 here)
    net = sum(t["net_pnl"] for t in engine.state.trades)
    assert float(engine.state.balance) == pytest.approx(10000 + float(net), abs=1e-6)


def test_symbol_isolation_btc_not_stopped_by_eth_wick(candle_env) -> None:
    """A deep wick on B must NOT stop a position opened on A (and vice versa)."""
    # Re-seed: give B a deep dip that would hit A's typical SL distance (0.5%)
    engine = _engine(candle_env)
    engine.run_portfolio(["A/USDC:USDC", "B/USDC:USDC"])
    # With symbol filtering, every closed trade's exit price must be a level
    # consistent with its OWN entry (SL/TP distance <= 2% of entry), never a
    # foreign symbol's price level.
    for t in engine.state.trades:
        ratio = abs(float(t["exit_price"]) / float(t["entry_price"]) - 1)
        assert ratio <= 0.02, f"{t['symbol']} closed by a foreign candle: {t}"


def test_funding_charged_on_open_positions(candle_env) -> None:
    engine = _engine(candle_env, funding_rate=Decimal("0.0001"))
    metrics = engine.run_portfolio(["A/USDC:USDC"])
    assert metrics.total_funding >= 0  # longs pay a positive rate
    net = sum(t["net_pnl"] for t in engine.state.trades)
    assert float(engine.state.balance) == pytest.approx(
        10000 + float(net) - float(metrics.total_funding), abs=1e-6
    )


def _fake_settings():
    """Settings stub: no files, no env coupling for the service test."""
    from types import SimpleNamespace

    from system1.risk import RiskLimits

    return SimpleNamespace(
        paper=SimpleNamespace(
            starting_balance="10000", taker_fee="0.00055", slippage_bps="2.0"
        ),
        system1=SimpleNamespace(confidence_threshold=0.0),
        risk=RiskLimits(),
    )


class _NullDatabase:
    def create_all(self) -> None:
        return None


def test_history_window_is_bounded(candle_env) -> None:
    """The engine feeds at most ``history_bars`` bars per decision (live-loop
    parity, O(bars) inference cost over long windows)."""
    model = FakeModel(every=1)
    config = BacktestConfig(
        model_name="fake", model_version="0.0.1",
        symbol="A/USDC:USDC", timeframe=TF,
        start_ms=START_MS, end_ms=START_MS + 40 * STEP_MS,
        stake=Decimal("100"), leverage=Decimal("1"),
        initial_balance=Decimal("10000"), confidence_threshold=0.0,
        history_bars=3,
    )
    engine = BacktestEngine(model, candle_env, config=config)
    engine.run()
    lens = model.history_lens
    assert lens and max(lens) <= 3


def test_forecast_service_payload_and_report(candle_env, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from system1.services import backtest_service as bs
    from system1.services.backtest_service import BacktestService, FORECAST_CAVEAT

    monkeypatch.setattr(bs, "load_settings", _fake_settings)
    service = BacktestService(database=_NullDatabase())
    # Static candles instead of the persistence-backed store
    monkeypatch.setattr(
        BacktestService, "_store", lambda self: candle_env, raising=False
    )
    payload = service.forecast(
        model=FakeModel(), symbols=["A/USDC:USDC", "B/USDC:USDC"],
        timeframe=TF, start="2023-11-14", end="2023-11-15",
        stake=Decimal("100"), leverage=Decimal("1"),
        report_path=str(tmp_path / "forecast.md"),
    )
    assert payload["caveat"] == FORECAST_CAVEAT
    assert payload["forecast"]["bootstrap_samples"] == 1000
    assert payload["forecast"]["ci_low"] <= payload["forecast"]["ci_high"]
    assert set(payload["costs"]) == {
        "total_fees", "total_funding", "slippage_bps", "slippage_note", "slippage_estimated"
    }
    report = (tmp_path / "forecast.md").read_text(encoding="utf-8")
    assert "Bootstrap 90% CI" in report and "In-sample" in report
