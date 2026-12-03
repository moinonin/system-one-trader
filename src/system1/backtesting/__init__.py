"""Backtesting layer (Spec §9)."""
from system1.backtesting.engine import BacktestConfig, BacktestEngine, BacktestMetrics, BacktestState
from system1.backtesting.metrics import BacktestMetrics as Metrics
from system1.backtesting.simulator import PaperBroker, SimulatedOrder
from system1.backtesting.validation import (
    validate_chronological_order,
    validate_no_lookahead,
    walk_forward_splits,
)

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestState",
    "Metrics",
    "PaperBroker",
    "SimulatedOrder",
    "validate_chronological_order",
    "validate_no_lookahead",
    "walk_forward_splits",
]