"""Online calibration monitor driven by GRG early-warning signals.

The live loop produces a stream of closed-trade outcomes.  This module turns
that stream into a deterministic calibration verdict:

* rolling expected-calibration error (ECE) between the entry head's
  ``probability_profitable`` and the realised win rate;
* GRG structural metrics (``norm_alpha_s_sil``, ``rho_pn_sq``) over rolling
  return chunks, which separate "does the strategy still have positive
  expectation?" from "are wins and losses co-occurring in a fragile way?";
* a GRG :class:`grg.EarlyWarningSystem` over a scale-free calibration-integrity
  stream ``alpha_t = 1 - ECE_t - rho_pn_sq_t``.  When alpha loses velocity and
  momentum the early-warning system flags the degradation before raw PnL
  collapses.

A monitor never mutates physics parameters on its own: it emits a
``RecalibrationRequest`` (reasons + concrete overrides) that an operator (or a
guarded automation) can apply.  This keeps live-trading policy changes explicit
and audit-able while still making drifting parameters self-diagnosing.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

try:  # pragma: no cover - grg is installed in the runtime environment
    import grg  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - deterministic fallback path
    grg = None  # type: ignore[assignment]


WIN_THRESHOLD = 0.0


@dataclass(frozen=True)
class CalibrationObservation:
    """One closed trade as seen by the calibration monitor."""

    trade_id: str
    symbol: str
    side: str
    realized_return: float
    realized_pnl: float
    stake: float
    timestamp_ms: int
    predicted_prob_profitable: float | None = None
    predicted_expected_return: float | None = None

    @property
    def won(self) -> bool:
        return self.realized_pnl > WIN_THRESHOLD


@dataclass
class CalibrationStatus:
    """Current calibration verdict and the evidence behind it."""

    n_observations: int
    rolling_win_rate: float
    rolling_mean_return: float
    rolling_pnl: float
    expected_calibration_error: float | None
    brier_score: float | None
    long_share: float
    grg_norm_alpha_s_sil: float | None
    grg_rho_pn_sq: float | None
    calibration_alpha: float
    ewi: float
    warning: bool
    collapse: bool
    recalibration_required: bool
    reasons: list[str] = field(default_factory=list)
    proposals: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecalibrationRequest:
    """Persistable request describing why and how to recalibrate."""

    generated_at_ms: int
    status: CalibrationStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_ms": self.generated_at_ms,
            "status": self.status.to_dict(),
        }


def expected_calibration_error(
    probabilities: Sequence[float],
    outcomes: Sequence[bool],
    *,
    n_bins: int = 10,
) -> float:
    """Equal-width ECE between predicted probabilities and binary outcomes."""
    if not probabilities:
        raise ValueError("expected_calibration_error requires at least one sample")
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length")
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for prob, outcome in zip(probabilities, outcomes):
        idx = min(n_bins - 1, max(0, int(float(prob) * n_bins)))
        bins[idx].append((float(prob), bool(outcome)))
    total = len(probabilities)
    error = 0.0
    for bucket in bins:
        if not bucket:
            continue
        bucket_prob = sum(p for p, _ in bucket) / len(bucket)
        bucket_rate = sum(1.0 for _, y in bucket if y) / len(bucket)
        error += (len(bucket) / total) * abs(bucket_prob - bucket_rate)
    return error


def brier_score(probabilities: Sequence[float], outcomes: Sequence[bool]) -> float:
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length")
    if not probabilities:
        raise ValueError("brier_score requires at least one sample")
    return sum((float(p) - (1.0 if y else 0.0)) ** 2 for p, y in zip(probabilities, outcomes)) / len(probabilities)


class OnlineCalibrationMonitor:
    """Rolling calibration + GRG early warning over closed trades."""

    def __init__(
        self,
        *,
        window_size: int = 40,
        min_samples: int = 12,
        ece_drift_threshold: float = 0.12,
        rate_drift_threshold: float = 0.35,
        long_bias_threshold: float = 0.75,
        grg_window: int = 20,
        ewi_threshold: float = 1.0,
        request_cooldown_s: float = 3600.0,
    ) -> None:
        if window_size < 4:
            raise ValueError("window_size must be >= 4")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.ece_drift_threshold = float(ece_drift_threshold)
        self.rate_drift_threshold = float(rate_drift_threshold)
        self.long_bias_threshold = float(long_bias_threshold)
        self.grg_window = int(grg_window)
        self.ewi_threshold = float(ewi_threshold)
        self.request_cooldown_s = float(request_cooldown_s)
        self._observations: deque[CalibrationObservation] = deque(maxlen=self.window_size)
        self._ews = self._build_ews()
        self._last_request_ms: int | None = None
        self._ews_replay: list[float] = []

    # -- lifecycle ---------------------------------------------------------
    def _build_ews(self):
        if grg is None:
            return None
        return grg.EarlyWarningSystem(
            window_size=min(20, max(4, self.window_size // 2)),
            alpha_ema=0.3,
            k=3,
            lambda_=0.1 * self.ewi_threshold,
            mu=3.0,
            nu=1.0,
            threshold=self.ewi_threshold,
            input_is_delta=False,
        )

    @property
    def observations(self) -> list[CalibrationObservation]:
        return list(self._observations)

    def reset(self) -> None:
        self._observations.clear()
        self._ews = self._build_ews()
        self._last_request_ms = None
        self._ews_replay = []

    # -- ingest ------------------------------------------------------------
    def push(self, observation: CalibrationObservation) -> CalibrationStatus:
        self._observations.append(observation)
        status = self.evaluate(now_ms=observation.timestamp_ms)
        if len(self._observations) >= self.min_samples and self._ews is not None:
            reading = self._ews.push(status.calibration_alpha)
            self._ews_replay.append(status.calibration_alpha)
            status = self.evaluate(now_ms=observation.timestamp_ms, reading=reading)
        return status

    # -- assessment --------------------------------------------------------
    def _grg_metrics(self) -> tuple[float | None, float | None]:
        if grg is None or len(self._observations) < 4:
            return None, None
        returns = [obs.realized_return for obs in self._observations]
        k = max(2, min(len(returns), len(returns) // 3))
        chunks: list[list[float]] = [
            [value * 100.0 for value in returns[i : i + k]]
            for i in range(0, len(returns), k)
            if len(returns[i : i + k]) >= 2
        ]
        if len(chunks) < 2:
            return None, None
        try:
            metrics = grg.calculate_moment_sgo_metrics(chunks, utility_power=1.1, ideal_alpha=-1.0)
        except Exception:  # pragma: no cover - degenerate input guard
            return None, None
        return (
            float(metrics.get("norm_alpha_s_sil", 0.0)),
            float(metrics.get("rho_pn_sq", 0.0)),
        )

    def evaluate(self, *, now_ms: int | None = None, reading: Any = None) -> CalibrationStatus:
        observations = list(self._observations)
        n = len(observations)
        returns = [obs.realized_return for obs in observations]
        pnls = [obs.realized_pnl for obs in observations]
        wins = sum(1 for obs in observations if obs.won)
        long_share = (
            sum(1 for obs in observations if obs.side.lower() == "long") / n if n else 0.0
        )
        prob_pairs = [
            (float(obs.predicted_prob_profitable), obs.won)
            for obs in observations
            if obs.predicted_prob_profitable is not None
        ]
        ece = (
            expected_calibration_error([p for p, _ in prob_pairs], [y for _, y in prob_pairs])
            if prob_pairs
            else None
        )
        brier = (
            brier_score([p for p, _ in prob_pairs], [y for _, y in prob_pairs])
            if prob_pairs
            else None
        )
        norm_alpha, rho_pn_sq = self._grg_metrics()
        calibration_alpha = float(
            min(1.0, max(0.0, 1.0 - (ece or 0.0) - (rho_pn_sq or 0.0)))
        )

        warning = bool(getattr(reading, "warning", False))
        collapse = bool(getattr(reading, "collapse", False))
        ewi = float(getattr(reading, "ewi", 0.0) or 0.0)
        warmed = n >= self.min_samples
        reasons: list[str] = []
        if warmed and ece is not None and ece > self.ece_drift_threshold:
            reasons.append("CALIBRATION_ECE_DRIFT")
        if warmed and n and (wins / n) < self.rate_drift_threshold:
            reasons.append("WIN_RATE_DEGRADATION")
        if warmed and returns and (sum(returns) / n) < 0.0:
            reasons.append("NEGATIVE_EXPECTANCY")
        if warmed and long_share >= self.long_bias_threshold:
            reasons.append("DIRECTIONAL_BIAS_DRIFT")
        if warmed and warning:
            reasons.append("GRG_EARLY_WARNING")
        if warmed and collapse:
            reasons.append("GRG_COLLAPSE")

        required = bool(reasons)
        proposals = self._proposals(reasons, long_share=long_share)
        status = CalibrationStatus(
            n_observations=n,
            rolling_win_rate=(wins / n) if n else 0.0,
            rolling_mean_return=(sum(returns) / n) if n else 0.0,
            rolling_pnl=sum(pnls),
            expected_calibration_error=ece,
            brier_score=brier,
            long_share=long_share,
            grg_norm_alpha_s_sil=norm_alpha,
            grg_rho_pn_sq=rho_pn_sq,
            calibration_alpha=calibration_alpha,
            ewi=ewi,
            warning=warning,
            collapse=collapse,
            recalibration_required=required,
            reasons=reasons,
            proposals=proposals,
        )
        return status

    @staticmethod
    def _proposals(reasons: Iterable[str], *, long_share: float) -> dict[str, float]:
        reasons = set(reasons)
        proposals: dict[str, float] = {}
        if "DIRECTIONAL_BIAS_DRIFT" in reasons:
            proposals["directional_logit_bias"] = 0.0
        if reasons & {"CALIBRATION_ECE_DRIFT", "GRG_EARLY_WARNING", "GRG_COLLAPSE"}:
            proposals["entry_conf_threshold_override"] = 0.45
            proposals["entry_min_prob_profitable_override"] = 0.35
        if reasons & {"NEGATIVE_EXPECTANCY", "WIN_RATE_DEGRADATION", "GRG_COLLAPSE"}:
            proposals["kelly_scale_max"] = 0.75
        if "GRG_COLLAPSE" in reasons:
            proposals["stake_multiplier"] = 0.5
        return proposals

    def should_emit_request(self, now_ms: int) -> bool:
        if self._last_request_ms is None:
            return True
        return (now_ms - self._last_request_ms) >= int(self.request_cooldown_s * 1000)

    def build_request(self, now_ms: int) -> RecalibrationRequest:
        self._last_request_ms = now_ms
        return RecalibrationRequest(generated_at_ms=now_ms, status=self.evaluate(now_ms=now_ms))

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "observations": [asdict(obs) for obs in self._observations],
            "ews_replay": list(self._ews_replay),
            "last_request_ms": self._last_request_ms,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "OnlineCalibrationMonitor":
        monitor = cls(**kwargs)
        target = Path(path)
        if not target.is_file():
            return monitor
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return monitor
        observations = payload.get("observations") or []
        for item in observations[-monitor.window_size :]:
            try:
                monitor.push(CalibrationObservation(**item))
            except TypeError:
                continue
        monitor._last_request_ms = payload.get("last_request_ms")
        return monitor


__all__ = [
    "CalibrationObservation",
    "CalibrationStatus",
    "OnlineCalibrationMonitor",
    "RecalibrationRequest",
    "brier_score",
    "expected_calibration_error",
]
