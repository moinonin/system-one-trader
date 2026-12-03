"""OHLCV integrity validation (Spec §8.3, §8.4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from system1.market_data.timeframes import timeframe_to_ms


@dataclass
class ValidationReport:
    total: int = 0
    errors: list[str] = None  # type: ignore[assignment]
    gaps: int = 0
    duplicates: int = 0

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []

    @property
    def valid(self) -> bool:
        return not self.errors and self.gaps == 0 and self.duplicates == 0

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "valid": self.valid,
            "errors": self.errors,
            "gaps": self.gaps,
            "duplicates": self.duplicates,
        }


def validate_ohlcv(
    rows: Sequence[Sequence[float]],
    timeframe: str,
    *,
    allow_gaps: bool = False,
    max_errors_reported: int = 20,
) -> ValidationReport:
    report = ValidationReport(total=len(rows))
    expected_step = timeframe_to_ms(timeframe)
    seen: set[int] = set()
    previous_ts: int | None = None

    for index, row in enumerate(rows):
        if len(row) < 6:
            report.errors.append(f"row {index}: expected 6 columns, got {len(row)}")
            continue
        ts, o, h, l, c, v = (float(x) for x in row[:6])
        if ts in seen:
            report.duplicates += 1
            report.errors.append(f"row {index}: duplicate timestamp {int(ts)}")
        seen.add(int(ts))
        if h < max(o, c):
            report.errors.append(f"row {index}: high {h} < max(open, close)")
        if l > min(o, c):
            report.errors.append(f"row {index}: low {l} > min(open, close)")
        if v < 0:
            report.errors.append(f"row {index}: negative volume {v}")
        if min(o, h, l, c) < 0:
            report.errors.append(f"row {index}: negative price")
        if previous_ts is not None and int(ts) > previous_ts:
            missing = (int(ts) - previous_ts) // expected_step - 1
            if missing > 0:
                report.gaps += int(missing)
        previous_ts = int(ts)

    if report.gaps and not allow_gaps:
        report.errors.append(f"{report.gaps} missing candle(s) detected")
    report.errors = report.errors[:max_errors_reported]
    return report


def detect_gaps(
    timestamps: Sequence[int], timeframe: str
) -> list[tuple[int, int]]:
    """Return ``(previous, next)`` pairs surrounding each gap."""
    if not timestamps:
        return []
    step = timeframe_to_ms(timeframe)
    ordered = sorted(int(t) for t in timestamps)
    gaps: list[tuple[int, int]] = []
    for prev, nxt in zip(ordered, ordered[1:]):
        if nxt - prev > step:
            gaps.append((prev, nxt))
    return gaps
