"""Automatic online recalibration from realised closed-trade outcomes.

The :class:`~system1.monitoring.online_calibration.OnlineCalibrationMonitor`
only *diagnoses* drift and writes an operator request.  This module closes the
loop without a human in the middle:

* it fits a small, monotone **Platt calibration** map
  ``p_cal = sigmoid(a * logit(p) + b)`` on the live ``probability_profitable``
  predictions versus realised wins, regularised towards the identity map so a
  handful of trades cannot swing it wildly;
* it derives a conservative **stake multiplier** and a **probability floor**
  from rolling expectancy, with a TTL so a bad window cannot lock the trader
  out forever;
* optionally it rebuilds the deployed artifact with the repository's
  calibration script, verifies the new manifest, backs up / restores on
  failure, and hot-swaps the running model.

The overlay is the part that genuinely uses live outcomes.  The heavy rebuild
uses the recorded calibration corpus; it is opt-in because that corpus is not
the live trade stream.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from system1.core.logging import get_logger
from system1.monitoring.online_calibration import (
    CalibrationObservation,
    CalibrationStatus,
)

logger = get_logger("system1.monitoring.auto_calibration")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUILD_COMMAND = (
    sys.executable,
    "-u",
    "scripts/build_and_calibrate_s1.py",
    "--timeframe",
    "15",
    "--corpus",
    "binance,rotich",
)


def _logit(probability: float) -> float:
    p = min(max(float(probability), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


# A probability floor must stay below the maximum the entry head can emit.
# Otherwise the floor is unreachable and silently blocks every trade until the
# overlay expires (2026-12-06 audit: floor 0.45 vs head cap 0.3867).
OVERLAY_FLOOR_HEADROOM = 0.98


def clamp_entry_prob_floor(
    entry_prob_floor: float,
    entry_prob_ceiling: float | None,
) -> float:
    """Cap a floor at the calibrated entry head's attainable maximum.

    ``entry_prob_ceiling`` is the highest ``probability_profitable`` the model
    can emit (for example the manifest's ``entry_prof_iso_max``).  A floor at
    or above that value can never be cleared, so keep a small headroom below
    it.  ``None`` disables the clamp for models that do not expose a ceiling.
    """
    floor = float(entry_prob_floor)
    if entry_prob_ceiling is None:
        return floor
    try:
        ceiling = float(entry_prob_ceiling)
    except (TypeError, ValueError):
        return floor
    if not 0.0 < ceiling <= 1.0:
        return floor
    return min(floor, max(0.0, ceiling * OVERLAY_FLOOR_HEADROOM))


@dataclass(frozen=True)
class CalibrationOverlay:
    """Runtime calibration map + conservative sizing policy.

    ``active`` is intentionally not stored: whether the overlay applies is a
    function of the current clock so an expired overlay cannot silently
    persist after a restart.
    """

    platt_a: float = 1.0
    platt_b: float = 0.0
    expected_return_scale: float = 1.0
    stake_multiplier: float = 1.0
    entry_prob_floor: float = 0.0
    fitted_at_ms: int = 0
    expires_at_ms: int = 0
    n_samples: int = 0
    reasons: tuple[str, ...] = field(default_factory=tuple)

    # -- policy -----------------------------------------------------------
    def is_active(self, now_ms: int | None = None) -> bool:
        if self.n_samples <= 0:
            return False
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        return self.expires_at_ms > now

    def calibrate_probability(self, probability: float) -> float:
        return min(
            1.0,
            max(0.0, _sigmoid(self.platt_a * _logit(probability) + self.platt_b)),
        )

    def calibrate_expected_return(self, expected_return: float) -> float:
        return float(expected_return) * self.expected_return_scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "expected_return_scale": self.expected_return_scale,
            "stake_multiplier": self.stake_multiplier,
            "entry_prob_floor": self.entry_prob_floor,
            "fitted_at_ms": self.fitted_at_ms,
            "expires_at_ms": self.expires_at_ms,
            "n_samples": self.n_samples,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CalibrationOverlay":
        return cls(
            platt_a=float(payload.get("platt_a", 1.0)),
            platt_b=float(payload.get("platt_b", 0.0)),
            expected_return_scale=float(payload.get("expected_return_scale", 1.0)),
            stake_multiplier=float(payload.get("stake_multiplier", 1.0)),
            entry_prob_floor=float(payload.get("entry_prob_floor", 0.0)),
            fitted_at_ms=int(payload.get("fitted_at_ms", 0) or 0),
            expires_at_ms=int(payload.get("expires_at_ms", 0) or 0),
            n_samples=int(payload.get("n_samples", 0) or 0),
            reasons=tuple(str(reason) for reason in payload.get("reasons", []) or []),
        )


def _fit_platt(
    probabilities: Sequence[float],
    outcomes: Sequence[bool],
    *,
    ridge: float = 1.0,
) -> tuple[float, float]:
    """Fit ``sigmoid(a*logit(p)+b)`` with a ridge prior toward identity.

    Returns ``(1.0, 0.0)`` when the window is too small or contains only one
    class; calibration must never invent a direction it has not observed.
    """
    if len(probabilities) < 8 or len(probabilities) != len(outcomes):
        return 1.0, 0.0
    y = np.asarray([1.0 if outcome else 0.0 for outcome in outcomes], dtype=np.float64)
    if y.min() == y.max():
        return 1.0, 0.0
    x = np.asarray([_logit(p) for p in probabilities], dtype=np.float64)

    try:
        from scipy.optimize import minimize
    except Exception:  # pragma: no cover - scipy is a sklearn dependency
        return 1.0, 0.0

    def objective(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = a * x + b
        # Stable binary cross-entropy.
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
        loss += 0.5 * ridge * ((a - 1.0) ** 2 + b**2) / len(x)
        return loss

    result = minimize(
        objective,
        x0=np.array([1.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.10, 3.0), (-2.0, 2.0)],
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return 1.0, 0.0
    return float(result.x[0]), float(result.x[1])


def fit_calibration_overlay(
    observations: Sequence[CalibrationObservation],
    status: CalibrationStatus,
    *,
    now_ms: int,
    ttl_s: float = 86_400.0,
    min_samples: int = 12,
    entry_prob_ceiling: float | None = None,
) -> CalibrationOverlay:
    """Build an :class:`CalibrationOverlay` from the rolling live window."""
    if status.n_observations < min_samples or not status.recalibration_required:
        return CalibrationOverlay(n_samples=status.n_observations, reasons=tuple(status.reasons))

    usable = [obs for obs in observations if obs.predicted_prob_profitable is not None]
    probabilities = [float(obs.predicted_prob_profitable) for obs in usable]
    outcomes = [obs.won for obs in usable]
    platt_a, platt_b = _fit_platt(probabilities, outcomes)

    predicted_returns = [
        float(obs.predicted_expected_return)
        for obs in usable
        if obs.predicted_expected_return is not None
    ]
    realized_returns = [
        obs.realized_return
        for obs in usable
        if obs.predicted_expected_return is not None
    ]
    expected_return_scale = 1.0
    if predicted_returns and realized_returns:
        mean_predicted = sum(predicted_returns) / len(predicted_returns)
        mean_realized = sum(realized_returns) / len(realized_returns)
        if mean_predicted > 0.0:
            ratio = mean_realized / mean_predicted
            # Only shrink, never inflate a model that has been too optimistic.
            expected_return_scale = min(1.0, max(0.25, ratio))

    win_rate = float(status.rolling_win_rate)
    stake_multiplier = min(1.0, max(0.25, win_rate / 0.5))
    entry_prob_floor = clamp_entry_prob_floor(
        min(0.45, max(0.25, win_rate)),
        entry_prob_ceiling,
    )

    return CalibrationOverlay(
        platt_a=round(platt_a, 6),
        platt_b=round(platt_b, 6),
        expected_return_scale=round(expected_return_scale, 6),
        stake_multiplier=round(stake_multiplier, 6),
        entry_prob_floor=round(entry_prob_floor, 6),
        fitted_at_ms=int(now_ms),
        expires_at_ms=int(now_ms + ttl_s * 1000.0),
        n_samples=status.n_observations,
        reasons=tuple(status.reasons),
    )


def load_overlay(path: str | Path) -> CalibrationOverlay:
    target = Path(path)
    if not target.is_file():
        return CalibrationOverlay()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return CalibrationOverlay()
    if not isinstance(payload, dict):
        return CalibrationOverlay()
    return CalibrationOverlay.from_dict(payload)


def save_overlay(overlay: CalibrationOverlay, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(overlay.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return out


@dataclass
class AutoCalibrationResult:
    triggered: bool
    overlay: CalibrationOverlay
    rebuild_scheduled: bool = False
    detail: str = ""


class AutoCalibrator:
    """Fit the live calibration overlay and optionally rebuild the artifact."""

    def __init__(
        self,
        *,
        overlay_path: str | Path = "data/calibration/active_overlay.json",
        audit_path: str | Path = "data/calibration/auto_calibration.json",
        model_dir: str | Path = "models/trader_s1_15m",
        build_command: Sequence[str] | None = None,
        rebuild_enabled: bool = False,
        overlay_ttl_s: float = 86_400.0,
        overlay_cooldown_s: float = 3_600.0,
        rebuild_cooldown_s: float = 21_600.0,
        rebuild_min_new_observations: int = 6,
        rebuild_timeout_s: float = 1_800.0,
        entry_prob_ceiling: float | None = None,
    ) -> None:
        self.overlay_path = Path(overlay_path)
        self.audit_path = Path(audit_path)
        self.model_dir = Path(model_dir)
        self.build_command = list(build_command or DEFAULT_BUILD_COMMAND)
        self.rebuild_enabled = bool(rebuild_enabled)
        self.overlay_ttl_s = float(overlay_ttl_s)
        self.overlay_cooldown_s = float(overlay_cooldown_s)
        self.rebuild_cooldown_s = float(rebuild_cooldown_s)
        self.rebuild_min_new_observations = max(1, int(rebuild_min_new_observations))
        self.rebuild_timeout_s = float(rebuild_timeout_s)
        self.entry_prob_ceiling = entry_prob_ceiling
        self._last_overlay_ms: int | None = None
        self._last_rebuild_ms: int | None = None
        self._observations_at_last_rebuild: int = 0
        # Observation count the last fitted overlay was trained on.  A refit
        # without new closed trades would rebuild the identical map and, worse,
        # re-arm a blocking overlay past its TTL (which is the designed escape
        # hatch when a frozen window keeps vetoing entries).  -1 = nothing
        # fitted yet, so the first fit only needs the ready conditions below.
        self._observations_at_last_overlay: int = -1
        self._load_audit()

    # -- audit ------------------------------------------------------------
    def _load_audit(self) -> None:
        if not self.audit_path.is_file():
            return
        try:
            payload = json.loads(self.audit_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        overlay = payload.get("overlay") or {}
        rebuild = payload.get("rebuild") or {}
        self._last_overlay_ms = overlay.get("fitted_at_ms")
        self._last_rebuild_ms = rebuild.get("attempted_at_ms")
        try:
            self._observations_at_last_overlay = int(overlay.get("n_samples") or 0)
        except (TypeError, ValueError):
            pass
        self._observations_at_last_rebuild = int(
            rebuild.get("n_observations", 0) or 0
        )

    def _write_audit(self, *, overlay: CalibrationOverlay, rebuild: dict[str, Any] | None = None) -> None:
        previous_rebuild: dict[str, Any] = {}
        if self.audit_path.is_file():
            try:
                previous = json.loads(self.audit_path.read_text(encoding="utf-8"))
                previous_rebuild = previous.get("rebuild") or {}
            except (OSError, ValueError):
                previous_rebuild = {}
        payload = {
            "updated_at_ms": int(time.time() * 1000),
            "overlay": overlay.to_dict(),
            "rebuild": rebuild if rebuild is not None else previous_rebuild,
        }
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )

    # -- overlay ----------------------------------------------------------
    def maybe_calibrate(
        self,
        *,
        status: CalibrationStatus,
        observations: Sequence[CalibrationObservation],
        now_ms: int,
    ) -> AutoCalibrationResult:
        current = load_overlay(self.overlay_path)
        ready = bool(status.recalibration_required) and status.n_observations >= 12
        if not ready:
            return AutoCalibrationResult(
                triggered=False,
                overlay=current,
                detail="calibration is within tolerance",
            )
        if (
            self._last_overlay_ms is not None
            and (now_ms - self._last_overlay_ms) < self.overlay_cooldown_s * 1000.0
        ):
            return AutoCalibrationResult(
                triggered=False,
                overlay=current,
                detail="overlay cool-down",
            )
        if status.n_observations <= self._observations_at_last_overlay:
            # The window has not produced a new closed trade since the last
            # fit: refitting would reproduce the identical overlay.  This skip
            # is what lets an expired overlay stay expired (and trading
            # resume) while zero trades keep the window frozen; a new closed
            # trade raises the count and re-enables the fit.
            return AutoCalibrationResult(
                triggered=False,
                overlay=current,
                detail="no new observations since last overlay",
            )

        overlay = fit_calibration_overlay(
            observations,
            status,
            now_ms=now_ms,
            ttl_s=self.overlay_ttl_s,
            entry_prob_ceiling=self.entry_prob_ceiling,
        )
        save_overlay(overlay, self.overlay_path)
        self._last_overlay_ms = now_ms
        self._observations_at_last_overlay = int(status.n_observations)
        rebuild_scheduled = self.should_rebuild(now_ms, status.n_observations)
        self._write_audit(overlay=overlay)
        logger.warning(
            "online_calibration_overlay_applied",
            reasons=status.reasons,
            platt_a=overlay.platt_a,
            platt_b=overlay.platt_b,
            stake_multiplier=overlay.stake_multiplier,
            entry_prob_floor=overlay.entry_prob_floor,
            n_samples=overlay.n_samples,
        )
        return AutoCalibrationResult(
            triggered=True,
            overlay=overlay,
            rebuild_scheduled=rebuild_scheduled,
        )

    def should_rebuild(self, now_ms: int, n_observations: int) -> bool:
        if not self.rebuild_enabled:
            return False
        if (
            self._last_rebuild_ms is not None
            and (now_ms - self._last_rebuild_ms) < self.rebuild_cooldown_s * 1000.0
        ):
            return False
        new_since = n_observations - self._observations_at_last_rebuild
        return new_since >= self.rebuild_min_new_observations

    # -- artifact rebuild -------------------------------------------------
    def run_rebuild(
        self, now_ms: int | None = None, *, n_observations: int = 0
    ) -> dict[str, Any]:
        """Run the calibration script; restore the old artifact on failure."""
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        if not self.rebuild_enabled:
            return {"status": "disabled"}
        if (
            self._last_rebuild_ms is not None
            and (now - self._last_rebuild_ms) < self.rebuild_cooldown_s * 1000.0
        ):
            return {"status": "cool-down"}

        lock_path = self.audit_path.parent / "auto_calibration.lock"
        try:
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return {"status": "skipped", "reason": "another calibration is running"}
        except OSError as exc:
            return {"status": "failed", "reason": f"cannot create lock: {exc}"}

        self._last_rebuild_ms = now
        started = time.time()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(started))
        backup_dir = (
            self.audit_path.parent.parent
            / "archives"
            / "models"
            / f"{self.model_dir.name}_auto_{stamp}"
        )
        log_path = self.audit_path.parent / "auto_calibration.log"
        result: dict[str, Any]
        restored = False
        try:
            if self.model_dir.is_dir():
                backup_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(self.model_dir, backup_dir)
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(
                    f"\n=== auto calibration {stamp} :: {' '.join(self.build_command)} ===\n"
                )
                log_file.flush()
                completed = subprocess.run(
                    self.build_command,
                    cwd=str(REPO_ROOT),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    timeout=self.rebuild_timeout_s,
                    check=False,
                )
            manifest_path = self.model_dir / "manifest.json"
            artifact_path = self.model_dir / "artifact.pkl"
            fresh_enough = artifact_path.is_file() and artifact_path.stat().st_mtime >= started - 5
            manifest: dict[str, Any] = {}
            if fresh_enough and manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if completed.returncode != 0 or not fresh_enough or not manifest:
                restored = self._restore_backup(backup_dir)
                result = {
                    "status": "failed",
                    "attempted_at_ms": now,
                    "returncode": completed.returncode,
                    "reason": "build did not produce a fresh artifact/manifest",
                    "restored": restored,
                    "log": str(log_path),
                }
            else:
                metadata = manifest.get("metadata") or {}
                result = {
                    "status": "success",
                    "attempted_at_ms": now,
                    "elapsed_s": round(time.time() - started, 2),
                    "backup": str(backup_dir),
                    "log": str(log_path),
                    "n_observations": n_observations,
                    "manifest": {
                        "entry_temp": metadata.get("entry_temp"),
                        "entry_ece_post_cal": metadata.get("entry_ece_post_cal"),
                        "entry_conf_threshold": metadata.get("entry_conf_threshold"),
                        "entry_min_prob_profitable": metadata.get("entry_min_prob_profitable"),
                        "entry_min_expected_return": metadata.get("entry_min_expected_return"),
                        "pos_temp": metadata.get("pos_temp"),
                        "pos_ece_post_cal": metadata.get("pos_ece_post_cal"),
                    },
                }
        except subprocess.TimeoutExpired:
            restored = self._restore_backup(backup_dir)
            result = {
                "status": "failed",
                "attempted_at_ms": now,
                "reason": f"calibration timed out after {self.rebuild_timeout_s:.0f}s",
                "restored": restored,
                "log": str(log_path),
            }
        except Exception as exc:  # pragma: no cover - defensive boundary
            restored = self._restore_backup(backup_dir)
            result = {
                "status": "failed",
                "attempted_at_ms": now,
                "reason": f"{type(exc).__name__}: {exc}",
                "restored": restored,
                "log": str(log_path),
            }
        finally:
            os.close(lock_fd)
            try:
                lock_path.unlink()
            except OSError:
                pass

        if result.get("status") == "success":
            self._observations_at_last_rebuild = int(n_observations)
        self._write_audit(overlay=load_overlay(self.overlay_path), rebuild=result)
        logger.warning(
            "online_calibration_artifact_rebuild",
            status=result.get("status"),
            restored=result.get("restored"),
            reason=result.get("reason"),
        )
        return result

    def _restore_backup(self, backup_dir: Path) -> bool:
        if not backup_dir.is_dir():
            return False
        try:
            if self.model_dir.is_dir():
                shutil.rmtree(self.model_dir)
            shutil.copytree(backup_dir, self.model_dir)
            return True
        except OSError:  # pragma: no cover - disk guard
            logger.exception("online_calibration_restore_failed", backup=str(backup_dir))
            return False


__all__ = [
    "AutoCalibrationResult",
    "AutoCalibrator",
    "CalibrationOverlay",
    "clamp_entry_prob_floor",
    "fit_calibration_overlay",
    "load_overlay",
    "save_overlay",
]
