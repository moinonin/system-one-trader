"""Lookahead detection and chronological validation (Spec §9.3)."""
from __future__ import annotations

from typing import Sequence

from system1.market_data.timeframes import timeframe_to_ms


def validate_no_lookahead(
    features_at_t: list[list[float]],
    candles: Sequence[Sequence[float]],
    decision_idx: int,
    timeframe: str,
) -> bool:
    """Assert features at decision_idx use only candles <= decision timestamp."""
    decision_ts = int(candles[decision_idx][0])
    for row in features_at_t:
        if int(row[0]) > decision_ts:
            return False
    return True


def validate_chronological_order(
    candles: Sequence[Sequence[float]], timeframe: str
) -> bool:
    step = timeframe_to_ms(timeframe)
    prev = -1
    for row in candles:
        ts = int(row[0])
        if prev >= 0 and ts <= prev:
            return False
        if prev >= 0 and ts - prev != step:
            return False
        prev = ts
    return True


def walk_forward_splits(
    n: int, train_frac: float = 0.6, val_frac: float = 0.2, n_splits: int = 5
) -> list[tuple[list[int], list[int], list[int]]]:
    """Generate chronological train/val/test splits for walk-forward validation."""
    splits = []
    for i in range(n_splits):
        train_end = int(n * train_frac * (i + 1) / n_splits)
        val_end = int(n * (train_frac + val_frac) * (i + 1) / n_splits)
        train = list(range(0, train_end))
        val = list(range(train_end, val_end))
        test = list(range(val_end, n))
        if train and val and test:
            splits.append((train, val, test))
    return splits


__all__ = [
    "validate_chronological_order",
    "validate_no_lookahead",
    "walk_forward_splits",
]