"""Replay engine: Tier A fill-level reconciliation (Sprint 20).

Replays *recorded fills* through the loop's accounting identity
(``system1.execution.accounting``) and compares against the ledger's recorded
net PnL. No model, no candles, no lookahead: the identity uses only values
already on the trade rows.

    replayed_net = (exit - entry) * qty * direction - fees + funding
    delta        = replayed_net - recorded_net

``funding`` is the recorded funding flow **signed from the position's
perspective** (positive = received, negative = paid) and is already part of
the ledger's recorded net — verified empirically against Freqtrade ledgers
(trades whose recorded net excludes funding surface as deltas here).

PASS requires every per-trade |delta| <= tolerance (default 0.01 USDT) and the
total delta within tolerance. Foreign ledgers (different fee reality) are
handled by using *recorded* fees in the identity; their realized cost rate is
reported separately as cost-model calibration (``cost_model``), not as failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable, Sequence

from system1.backtesting.ledgers import RecordedTrade

__all__ = ["ReconciliationReport", "ReplayEngine"]

DEFAULT_TOLERANCE = Decimal("0.01")
MODEL_TAKER_FEE_BPS = Decimal("5.5")


@dataclass
class ReconciliationReport:
    ledger: str
    adapter: str
    tolerance: Decimal
    rows: list[dict] = field(default_factory=list)
    recorded_total: Decimal = Decimal("0")
    replayed_total: Decimal = Decimal("0")
    delta_total: Decimal = Decimal("0")
    max_abs_delta: Decimal = Decimal("0")
    mean_abs_delta: Decimal = Decimal("0")
    trade_count: int = 0
    passed: bool = False
    cost_model: dict = field(default_factory=dict)

    def summary_line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"{status} | {self.adapter} | Trades {self.trade_count} | "
            f"Recorded {self.recorded_total:+,.4f} | Replayed {self.replayed_total:+,.4f} | "
            f"Max |delta| {self.max_abs_delta:.4f} | "
            f"Fee {self.cost_model.get('realized_fee_bps', 0):.2f} bps vs model "
            f"{self.cost_model.get('model_taker_fee_bps', 0):.2f} bps"
        )


class ReplayEngine:
    def __init__(self, *, tolerance: Decimal = DEFAULT_TOLERANCE) -> None:
        self.tolerance = Decimal(tolerance)

    def replay(
        self,
        trades: Sequence[RecordedTrade],
        *,
        ledger: str = "",
        adapter: str = "",
    ) -> ReconciliationReport:
        rows: list[dict] = []
        recorded_total = Decimal("0")
        replayed_total = Decimal("0")
        total_fees = Decimal("0")
        total_notional = Decimal("0")

        for trade in trades:
            direction = 1 if trade.side == "long" else -1
            gross = (trade.exit_price - trade.entry_price) * trade.quantity * direction
            replayed_net = gross - trade.fees + trade.funding_fees
            recorded_net = trade.realized_profit if trade.realized_profit is not None else Decimal("0")
            delta = replayed_net - recorded_net
            notional = trade.entry_price * trade.quantity + trade.exit_price * trade.quantity
            fee_bps = (trade.fees / notional * Decimal("10000")) if notional else Decimal("0")

            recorded_total += recorded_net
            replayed_total += replayed_net
            total_fees += trade.fees
            total_notional += notional
            rows.append(
                {
                    "trade_id": trade.trade_id,
                    "symbol": trade.symbol,
                    "side": trade.side,
                    "recorded_net": recorded_net,
                    "replayed_net": replayed_net,
                    "delta": delta,
                    "recorded_fees": trade.fees,
                    "fee_bps": fee_bps,
                    "funding_fees": trade.funding_fees,
                    "exit_reason": trade.exit_reason,
                    "passed": abs(delta) <= self.tolerance,
                }
            )

        abs_deltas = [abs(row["delta"]) for row in rows]
        max_abs_delta = max(abs_deltas) if abs_deltas else Decimal("0")
        mean_abs_delta = (sum(abs_deltas, Decimal("0")) / len(abs_deltas)) if abs_deltas else Decimal("0")
        delta_total = replayed_total - recorded_total
        realized_fee_bps = (total_fees / total_notional * Decimal("10000")) if total_notional else Decimal("0")
        passed = bool(rows) and all(row["passed"] for row in rows) and abs(delta_total) <= self.tolerance

        return ReconciliationReport(
            ledger=str(ledger),
            adapter=str(adapter),
            tolerance=self.tolerance,
            rows=rows,
            recorded_total=recorded_total,
            replayed_total=replayed_total,
            delta_total=delta_total,
            max_abs_delta=max_abs_delta,
            mean_abs_delta=mean_abs_delta,
            trade_count=len(rows),
            passed=passed,
            cost_model={
                "realized_fee_bps": realized_fee_bps,
                "model_taker_fee_bps": MODEL_TAKER_FEE_BPS,
                "fee_bps_min": min((row["fee_bps"] for row in rows), default=Decimal("0")),
                "fee_bps_max": max((row["fee_bps"] for row in rows), default=Decimal("0")),
            },
        )

    def replay_ledger(self, adapter) -> ReconciliationReport:
        """Reconcile everything a ledger adapter yields."""
        return self.replay(
            adapter.load(),
            ledger=str(adapter.path),
            adapter=type(adapter).__name__,
        )


def iter_trades(trades: Iterable[RecordedTrade]) -> list[RecordedTrade]:
    return list(trades)
