"""Calibrated dual-head System 1 decision engine (`trader-s1`, Spec §4.1–§4.4).

Combines:
1. Soft-cross-entropy teacher distillation head (trained on blended Jev soft
   probabilities + fee-adjusted empirical outcomes).
2. Non-linear Histogram Gradient Boosted Trees (`HistGradientBoostingClassifier`
   & `HistGradientBoostingRegressor`) for return, risk (MAE), and non-linear regimes.
3. Chronological validation-split Temperature Scaling + Isotonic Probability
   Calibration + Risk-Adjusted Entry Thresholding.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from .contracts import (
    EntryAction,
    EntryDecision,
    PositionAction,
    PositionDecision,
    validate_entry_decision,
    validate_position_decision,
)
from .features import (
    ENTRY_FEATURE_NAMES,
    FEATURE_VERSION,
    POSITION_FEATURE_NAMES,
    build_entry_vector,
    build_position_vector,
    entry_range_pct_from_candles,
)
from .physics import (
    DEFAULT_PHYSICS_CONFIG_PATH,
    PhysicsConfig,
    first_principles_excursion_bounds,
    first_principles_expected_return,
    first_principles_kelly_multiplier,
    load_physics_config,
)

MODEL_NAME = "trader-s1"
MODEL_VERSION = "1.0.0"

ENTRY_CLASSES: list[EntryAction] = ["GO_LONG", "GO_SHORT", "DO_NOTHING"]
POSITION_CLASSES: list[PositionAction] = [
    "HOLD",
    "EXIT",
    "REDUCE_POSITION",
    "INCREASE_POSITION",
]


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(temp, 1e-3)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    e = np.exp(np.clip(shifted, -40.0, 40.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def _fit_soft_softmax(
    X: np.ndarray,
    soft_probs: np.ndarray,
    reg: float = 1e-2,
    steps: int = 600,
    lr: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multinomial head against soft probability targets."""
    n, d = X.shape
    k = soft_probs.shape[1]
    W = np.zeros((d, k), dtype=np.float64)
    b = np.zeros(k, dtype=np.float64)
    for _ in range(steps):
        p = _softmax(X @ W + b)
        err = p - soft_probs
        grad_W = (X.T @ err) / max(n, 1) + reg * W
        grad_b = np.mean(err, axis=0)
        W -= lr * grad_W
        b -= lr * grad_b
    return W, b


def _fit_temperature(logits: np.ndarray, hard_y: np.ndarray) -> float:
    """Grid-search temperature T in [0.3, 6.5] minimizing NLL + Brier on validation."""
    best_t = 1.0
    best_loss = float("inf")
    n = len(hard_y)
    if n == 0:
        return 1.0
    k = logits.shape[1]
    one_hot = np.eye(k)[hard_y]
    for t in np.linspace(0.3, 6.5, 125):
        probs = np.clip(_softmax(logits, float(t)), 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(np.log(probs[np.arange(n), hard_y])))
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
        loss = 0.7 * nll + 0.3 * brier
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return best_t


def _oof_trade_scores(
    X: np.ndarray,
    soft_probs: np.ndarray,
    hard_y: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Out-of-fold ``P(not DO_NOTHING)`` scores for calibration.

    The profitability isotonic mapper was previously fitted on the ~15%
    validation slice alone.  With a low profitability base rate the fitted
    mapping saturated far below the deployed ``min_prob_profitable`` gate
    (e.g. capped at 0.33 against a 0.35 threshold), silently abstaining on
    every bar.  Cross-fitting the classifier and collecting out-of-fold scores
    over the whole training split gives the calibrator enough support across
    the score range without leaking validation/holdout labels.
    """
    n = len(X)
    scores = np.full(n, np.nan, dtype=np.float64)
    if n < n_splits * 4:
        return scores
    kf = KFold(n_splits=n_splits, shuffle=False)
    for tr_idx, va_idx in kf.split(X):
        mu = np.mean(X[tr_idx], axis=0)
        sd = np.std(X[tr_idx], axis=0) + 1e-6
        X_tr = np.clip((X[tr_idx] - mu) / sd, -8.0, 8.0)
        X_va = np.clip((X[va_idx] - mu) / sd, -8.0, 8.0)
        W, b = _fit_soft_softmax(X_tr, soft_probs[tr_idx])
        gbdt = HistGradientBoostingClassifier(
            max_iter=140,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.5,
            random_state=42,
        )
        gbdt.fit(X[tr_idx], hard_y[tr_idx])
        soft_p = np.clip(_softmax(X_va @ W + b), 1e-5, 1.0 - 1e-5)
        gbdt_raw = gbdt.predict_proba(X[va_idx])
        gbdt_p = np.zeros((len(va_idx), len(ENTRY_CLASSES)), dtype=np.float64)
        for col_idx, cls_id in enumerate(gbdt.classes_):
            gbdt_p[:, int(cls_id)] = gbdt_raw[:, col_idx]
        gbdt_p = np.clip(gbdt_p, 1e-5, 1.0 - 1e-5)
        probs = _softmax(0.45 * np.log(soft_p) + 0.55 * np.log(gbdt_p), 1.0)
        scores[va_idx] = 1.0 - probs[:, 2]
    return scores


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return 0.0
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(acc[mask]) - np.mean(conf[mask])))
    return float(ece)


class SystemOneTraderModel:
    """Deterministic, CPU-native System 1 trading decision engine."""

    def __init__(self, physics_config_path: str | Path | None = None) -> None:
        self.model_name = MODEL_NAME
        self.model_version = MODEL_VERSION
        self.feature_version = FEATURE_VERSION
        self.physics_config_path: Path | None = Path(physics_config_path) if physics_config_path else None
        self.physics_config: PhysicsConfig = load_physics_config(self.physics_config_path)

        # Feature scalers (mean / std fitted on train split only)
        self.entry_mean: np.ndarray | None = None
        self.entry_std: np.ndarray | None = None
        self.pos_mean: np.ndarray | None = None
        self.pos_std: np.ndarray | None = None

        # Entry ensemble
        self.entry_soft_W: np.ndarray | None = None
        self.entry_soft_b: np.ndarray | None = None
        self.entry_gbdt: HistGradientBoostingClassifier | None = None
        self.entry_ret_reg: HistGradientBoostingRegressor | None = None
        self.entry_risk_reg: HistGradientBoostingRegressor | None = None
        self.entry_temp: float = 1.0
        self.entry_prof_iso: IsotonicRegression | None = None
        self.entry_conf_threshold: float = 0.48
        self.entry_min_prob_profitable: float = 0.48
        self.entry_min_expected_return: float = 0.0010

        # Position-management ensemble
        self.pos_soft_W: np.ndarray | None = None
        self.pos_soft_b: np.ndarray | None = None
        self.pos_gbdt: HistGradientBoostingClassifier | None = None
        self.pos_rem_ret_reg: HistGradientBoostingRegressor | None = None
        self.pos_temp: float = 1.0

        self.metadata: dict[str, Any] = {}

    def _physics_config_file(self) -> Path:
        """Resolve the YAML file backing the physics overrides."""
        if self.physics_config_path is not None:
            return self.physics_config_path
        env_path = os.environ.get("TRADER_S1_PHYSICS_CONFIG")
        if env_path:
            return Path(env_path)
        return DEFAULT_PHYSICS_CONFIG_PATH

    def _get_physics_config(self) -> PhysicsConfig:
        """Return the physics overrides, reloading them when the YAML changed.

        The overrides in ``config/physics.yaml`` are meant to be tunable while
        the platform runs ("Edit any value below to override runtime SL/TP/Kelly
        behavior without retraining").  Caching the parsed file forever would
        make those edits invisible until the process restarted, so the file's
        mtime is checked and the config re-parsed only when it actually
        changed.  The per-call ``stat`` is cheap and keeps the hot path
        allocation-free.
        """
        path = self._physics_config_file()
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            stamp = None
        cached_stamp = getattr(self, "_physics_config_stamp", None)
        cfg = getattr(self, "physics_config", None)
        if cfg is None or stamp != cached_stamp:
            cfg = load_physics_config(self.physics_config_path)
            self.physics_config = cfg
            self._physics_config_stamp = stamp
        return cfg

    def reload_physics_config(self, config_path: str | Path | None = None) -> PhysicsConfig:
        """Reload first-principles SL/TP/Kelly overrides from YAML."""
        if config_path is not None:
            self.physics_config_path = Path(config_path)
        self.physics_config = load_physics_config(getattr(self, "physics_config_path", None))
        return self.physics_config

    def _scale_entry(self, X: np.ndarray) -> np.ndarray:
        assert self.entry_mean is not None and self.entry_std is not None
        return np.clip((X - self.entry_mean) / self.entry_std, -8.0, 8.0)

    def _scale_pos(self, X: np.ndarray) -> np.ndarray:
        assert self.pos_mean is not None and self.pos_std is not None
        return np.clip((X - self.pos_mean) / self.pos_std, -8.0, 8.0)

    def _entry_raw_logits(self, X_raw: np.ndarray) -> np.ndarray:
        Xs = self._scale_entry(X_raw)
        soft_p = np.clip(_softmax(Xs @ self.entry_soft_W + self.entry_soft_b), 1e-5, 1.0 - 1e-5)
        gbdt_raw = self.entry_gbdt.predict_proba(X_raw)
        gbdt_p = np.zeros((len(X_raw), len(ENTRY_CLASSES)), dtype=np.float64)
        for col_idx, cls_id in enumerate(self.entry_gbdt.classes_):
            gbdt_p[:, int(cls_id)] = gbdt_raw[:, col_idx]
        gbdt_p = np.clip(gbdt_p, 1e-5, 1.0 - 1e-5)
        # Log-linear opinion pool (45% distilled Jev soft head + 55% GBDT)
        return 0.45 * np.log(soft_p) + 0.55 * np.log(gbdt_p)

    def _pos_raw_logits(self, X_raw: np.ndarray) -> np.ndarray:
        Xs = self._scale_pos(X_raw)
        soft_p = np.clip(_softmax(Xs @ self.pos_soft_W + self.pos_soft_b), 1e-5, 1.0 - 1e-5)
        gbdt_raw = self.pos_gbdt.predict_proba(X_raw)
        gbdt_p = np.zeros((len(X_raw), len(POSITION_CLASSES)), dtype=np.float64)
        for col_idx, cls_id in enumerate(self.pos_gbdt.classes_):
            gbdt_p[:, int(cls_id)] = gbdt_raw[:, col_idx]
        gbdt_p = np.clip(gbdt_p, 1e-5, 1.0 - 1e-5)
        return 0.45 * np.log(soft_p) + 0.55 * np.log(gbdt_p)

    def fit_entry(
        self,
        X_train: np.ndarray,
        soft_probs_train: np.ndarray,
        hard_y_train: np.ndarray,
        realized_ret_train: np.ndarray,
        realized_risk_train: np.ndarray,
        profitable_train: np.ndarray,
        X_val: np.ndarray,
        hard_y_val: np.ndarray,
        realized_ret_val: np.ndarray,
        profitable_val: np.ndarray,
        trade_side_val: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Train & calibrate Entry head strictly on chronological train -> val."""
        self.entry_mean = np.mean(X_train, axis=0)
        self.entry_std = np.std(X_train, axis=0) + 1e-6
        Xs_tr = self._scale_entry(X_train)

        self.entry_soft_W, self.entry_soft_b = _fit_soft_softmax(Xs_tr, soft_probs_train)

        self.entry_gbdt = HistGradientBoostingClassifier(
            max_iter=140,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.5,
            random_state=42,
        )
        self.entry_gbdt.fit(X_train, hard_y_train)

        self.entry_ret_reg = HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=42,
        )
        self.entry_ret_reg.fit(X_train, realized_ret_train)

        self.entry_risk_reg = HistGradientBoostingRegressor(
            max_iter=100,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=42,
        )
        self.entry_risk_reg.fit(X_train, np.maximum(realized_risk_train, 0.001))

        # Calibrate temperature on validation, then refit the profitability
        # isotonic mapper on out-of-fold training scores + validation scores.
        # Fitting on validation alone (142 rows) produced a mapping capped near
        # 0.33, so a 0.35 gate rejected every trade.  The cross-fitted scores
        # give the calibrator support across the whole score range.
        val_logits = self._entry_raw_logits(X_val)
        self.entry_temp = _fit_temperature(val_logits, hard_y_val)
        val_probs = _softmax(val_logits, self.entry_temp)
        raw_trade_score = 1.0 - val_probs[:, 2]  # P(not DO_NOTHING)

        oof_scores = _oof_trade_scores(X_train, soft_probs_train, hard_y_train)
        oof_mask = np.isfinite(oof_scores)
        if np.sum(oof_mask) >= max(40, int(0.5 * len(oof_scores))):
            cal_scores = np.concatenate([oof_scores[oof_mask], raw_trade_score])
            cal_targets = np.concatenate(
                [profitable_train[oof_mask], profitable_val]
            ).astype(np.float64)
        else:
            cal_scores = raw_trade_score
            cal_targets = profitable_val.astype(np.float64)
        self.entry_prof_iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip")
        self.entry_prof_iso.fit(cal_scores, cal_targets)

        # Tune entry gates on validation split via DualObjectiveSGOHyperOptLoss (`grg`).
        # This block mirrors the deployed entry policy: directional prior, dominant
        # directional side, and (when enabled) first-principles expected return.
        cfg = self._get_physics_config()
        fee = float(cfg.round_trip_fee_pct)
        val_logits_live = val_logits.copy()
        if cfg.entry_directional_logit_bias != 0.0:
            half_bias = 0.5 * float(cfg.entry_directional_logit_bias)
            val_logits_live[:, 0] += half_bias
            val_logits_live[:, 1] -= half_bias
        val_probs_live = _softmax(val_logits_live, self.entry_temp)
        dir_idx = np.where(val_probs_live[:, 0] >= val_probs_live[:, 1], 0, 1)
        conf = val_probs_live[np.arange(len(dir_idx)), dir_idx]
        val_trade_mass = 1.0 - val_probs_live[:, 2]
        val_pprof = self.entry_prof_iso.predict(val_trade_mass)
        pred_dir = np.where(dir_idx == 0, 1.0, -1.0)

        if cfg.entry_use_first_principles_exp_ret:
            atr_idx = ENTRY_FEATURE_NAMES.index("atr_pct_14")
            tf_idx = ENTRY_FEATURE_NAMES.index("timeframe_mins")
            atrs = np.maximum(X_val[:, atr_idx], 0.003)
            tfs = np.maximum(X_val[:, tf_idx], 1.0)
            sl_arr = np.empty(len(X_val), dtype=np.float64)
            tp_arr = np.empty(len(X_val), dtype=np.float64)
            for i, (a, t) in enumerate(zip(atrs, tfs)):
                sl_arr[i], tp_arr[i] = first_principles_excursion_bounds(
                    atr_pct=float(a),
                    timeframe_mins=float(t),
                    horizon_hr=cfg.entry_horizon_hr,
                    cfg=cfg,
                )
            exp_ret_arr = (
                cfg.entry_exp_ret_c_tp * val_pprof * tp_arr
                - cfg.entry_exp_ret_c_sl * (1.0 - val_pprof) * sl_arr
                - fee
            )
        else:
            val_signed = self.entry_ret_reg.predict(X_val)
            exp_ret_arr = np.where(
                dir_idx == 0,
                np.maximum(val_signed - fee, (val_pprof - 0.46) * 0.03),
                np.maximum(-val_signed - fee, (val_pprof - 0.46) * 0.03),
            )

        best_loss = float("inf")
        best_thr = 0.40
        best_pprof = 0.25
        best_min_exp = 0.0010
        best_grg_diag: dict[str, float] = {}

        try:
            import grg  # type: ignore[import-untyped]
        except Exception:
            grg = None

        grg_chunk_size = 10
        grg_min_chunks = 5
        grg_min_trades = grg_chunk_size * grg_min_chunks
        use_grg = grg is not None and len(X_val) >= grg_min_trades
        min_trades_required = grg_min_trades if use_grg else 4

        for c_thr in (0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35, 0.40, 0.45, 0.48, 0.55):
            for p_thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                for m_exp in (-0.002, 0.0, 0.0005, 0.0010):
                    active = (
                        (conf >= c_thr)
                        & (val_pprof >= p_thr)
                        & (exp_ret_arr >= m_exp)
                    )
                    n_taken = int(np.sum(active))
                    if n_taken < min_trades_required:
                        continue
                    aligned_ret = pred_dir[active] * realized_ret_val[active] - fee
                    if not np.all(np.isfinite(aligned_ret)):
                        continue

                    if use_grg:
                        profits_usdt = aligned_ret * 100.0
                        m_chunks = n_taken // grg_chunk_size
                        units = [
                            profits_usdt[i * grg_chunk_size : (i + 1) * grg_chunk_size]
                            for i in range(m_chunks)
                        ]
                        gm = grg.calculate_moment_sgo_metrics(units, utility_power=1.1, ideal_alpha=-1.0)
                        norm_alpha = float(gm.get("norm_alpha_s_sil", gm.get("normalized_alpha_s_sil", 1.0)))
                        rho_pn_sq = float(gm.get("rho_pn_sq", 1.0))
                        loss = -float(np.sum(profits_usdt)) + 500.0 * norm_alpha + 500.0 * rho_pn_sq
                    else:
                        mean_r = float(np.mean(aligned_ret))
                        std_r = float(np.std(aligned_ret)) + 1e-4
                        loss = -((mean_r / std_r) * np.sqrt(n_taken))
                        norm_alpha = 0.0
                        rho_pn_sq = 0.0

                    if not np.isfinite(loss):
                        continue

                    if loss < best_loss:
                        best_loss = loss
                        best_thr = c_thr
                        best_pprof = p_thr
                        best_min_exp = m_exp
                        best_grg_diag = {
                            "val_grg_loss": round(loss, 3),
                            "val_norm_alpha_s_sil": round(norm_alpha, 4),
                            "val_rho_pn_sq": round(rho_pn_sq, 4),
                            "val_trades_taken": n_taken,
                        }

        self.entry_conf_threshold = best_thr
        self.entry_min_prob_profitable = best_pprof
        self.entry_min_expected_return = best_min_exp

        ece_before = expected_calibration_error(_softmax(val_logits_live, 1.0), hard_y_val)
        ece_after = expected_calibration_error(val_probs_live, hard_y_val)
        return {
            "entry_temp": round(self.entry_temp, 4),
            "entry_ece_pre_cal": round(ece_before, 4),
            "entry_ece_post_cal": round(ece_after, 4),
            "entry_prof_iso_min": round(float(np.min(val_pprof)), 4),
            "entry_prof_iso_max": round(float(np.max(val_pprof)), 4),
            "entry_conf_threshold": self.entry_conf_threshold,
            "entry_min_prob_profitable": self.entry_min_prob_profitable,
            "entry_min_expected_return": self.entry_min_expected_return,
            **best_grg_diag,
        }

    def fit_position(
        self,
        X_train: np.ndarray,
        soft_probs_train: np.ndarray,
        hard_y_train: np.ndarray,
        rem_ret_train: np.ndarray,
        X_val: np.ndarray,
        hard_y_val: np.ndarray,
    ) -> dict[str, float]:
        """Train & calibrate Position-Management head strictly on train -> val."""
        self.pos_mean = np.mean(X_train, axis=0)
        self.pos_std = np.std(X_train, axis=0) + 1e-6
        Xs_tr = self._scale_pos(X_train)

        self.pos_soft_W, self.pos_soft_b = _fit_soft_softmax(Xs_tr, soft_probs_train)

        self.pos_gbdt = HistGradientBoostingClassifier(
            max_iter=130,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.5,
            random_state=42,
        )
        self.pos_gbdt.fit(X_train, hard_y_train)

        self.pos_rem_ret_reg = HistGradientBoostingRegressor(
            max_iter=110,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=42,
        )
        self.pos_rem_ret_reg.fit(X_train, rem_ret_train)

        val_logits = self._pos_raw_logits(X_val)
        self.pos_temp = _fit_temperature(val_logits, hard_y_val)
        ece_before = expected_calibration_error(_softmax(val_logits, 1.0), hard_y_val)
        ece_after = expected_calibration_error(_softmax(val_logits, self.pos_temp), hard_y_val)
        return {
            "pos_temp": round(self.pos_temp, 4),
            "pos_ece_pre_cal": round(ece_before, 4),
            "pos_ece_post_cal": round(ece_after, 4),
        }

    def _entry_reason_codes(
        self,
        feats: dict[str, float],
        action: EntryAction,
        confidence: float,
        prob_prof: float,
    ) -> list[str]:
        codes: list[str] = []
        if action == "DO_NOTHING":
            if feats.get("active_pairlocks", 0) > 0:
                codes.append("PAIRLOCK_CAUTION")
            if feats.get("prior_consecutive_losses", 0) >= 3:
                codes.append("CONSECUTIVE_LOSS_COOLDOWN")
            if prob_prof < self.entry_min_prob_profitable:
                codes.append("INSUFFICIENT_PROFIT_PROBABILITY")
            if not codes:
                codes.append("LOW_EDGE_NO_TRADE")
            return codes[:4]

        if action == "GO_LONG":
            if feats.get("ret_3", 0) > 0 or feats.get("ema_trend_spread", 0) > 0:
                codes.append("POSITIVE_MOMENTUM")
            elif feats.get("rsi_14", 0) < -0.25 or feats.get("bb_position", 0) < -0.8:
                codes.append("OVERSOLD_MEAN_REVERSION")
        else:
            if feats.get("ret_3", 0) < 0 or feats.get("ema_trend_spread", 0) < 0:
                codes.append("NEGATIVE_MOMENTUM")
            elif feats.get("rsi_14", 0) > 0.25 or feats.get("bb_position", 0) > 0.8:
                codes.append("OVERBOUGHT_MEAN_REVERSION")

        if feats.get("atr_pct_14", 0) < 0.025:
            codes.append("FAVOURABLE_VOLATILITY")
        if feats.get("prior_pair_win_rate", 0.45) >= 0.52:
            codes.append("STRONG_PAIR_TRACK_RECORD")
        if confidence >= 0.65:
            codes.append("HIGH_MODEL_CONFIDENCE")
        if not codes:
            codes.append("QUANT_SIGNAL_ALIGNMENT")
        return codes[:4]

    def evaluate_entry(
        self,
        symbol: str,
        timeframe: str,
        ohlcv: Sequence[Sequence[float]],
        context: dict[str, Any] | None = None,
        base_stake: float = 100.0,
        default_leverage: float = 1.0,
    ) -> EntryDecision:
        """Run fast (<2ms) calibrated System 1 entry evaluation."""
        t0 = time.perf_counter()
        vec, feats = build_entry_vector(ohlcv, context)
        X = vec.reshape(1, -1)

        logits = self._entry_raw_logits(X).copy()
        cfg = self._get_physics_config()
        if cfg.entry_directional_logit_bias != 0.0:
            half_bias = 0.5 * float(cfg.entry_directional_logit_bias)
            logits[0, 0] += half_bias
            logits[0, 1] -= half_bias
        probs = _softmax(logits, self.entry_temp)[0]
        eff_conf_thr = (
            cfg.entry_conf_threshold_override
            if cfg.entry_conf_threshold_override is not None
            else self.entry_conf_threshold
        )
        eff_pprof_thr = (
            cfg.entry_min_prob_profitable_override
            if cfg.entry_min_prob_profitable_override is not None
            else self.entry_min_prob_profitable
        )
        eff_min_exp = (
            cfg.entry_min_expected_return_override
            if cfg.entry_min_expected_return_override is not None
            else self.entry_min_expected_return
        )

        # Evaluate dominant directional side against configured thresholds so loose
        # thresholds are respected rather than silently vetoed by class-2 argmax.
        dir_idx = 0 if float(probs[0]) >= float(probs[1]) else 1
        dir_action: EntryAction = ENTRY_CLASSES[dir_idx]
        dir_conf = float(probs[dir_idx])

        atr = max(feats.get("atr_pct_14", 0.008), 0.003)
        tf_mins = max(feats.get("timeframe_mins", 15.0), 1.0)
        # Point-in-time open range pct of the last CLOSED decision bar. Never
        # uses max_rate/min_rate (whole-hold excursion = lookahead leakage).
        entry_range_pct = entry_range_pct_from_candles(ohlcv, tf_mins)
        fp_sl, fp_tp = first_principles_excursion_bounds(
            atr_pct=atr,
            timeframe_mins=tf_mins,
            horizon_hr=cfg.entry_horizon_hr,
            cfg=cfg,
        )

        trade_mass = float(1.0 - probs[2])
        prob_prof = float(self.entry_prof_iso.predict([trade_mass])[0]) if self.entry_prof_iso else trade_mass
        if cfg.entry_use_first_principles_exp_ret:
            exp_ret = first_principles_expected_return(
                prob_profitable=prob_prof,
                take_profit=fp_tp,
                stop_loss=fp_sl,
                cfg=cfg,
            )
        else:
            signed_move = float(self.entry_ret_reg.predict(X)[0])
            if dir_action == "GO_LONG":
                exp_ret = max(signed_move - cfg.round_trip_fee_pct, (prob_prof - 0.46) * 0.03)
            else:
                exp_ret = max(-signed_move - cfg.round_trip_fee_pct, (prob_prof - 0.46) * 0.03)
        est_risk = float(np.clip(self.entry_risk_reg.predict(X)[0], 0.0020, 0.20))

        action: EntryAction = dir_action
        out_probs = probs.copy()
        if (
            dir_conf < eff_conf_thr
            or prob_prof < eff_pprof_thr
            or exp_ret < eff_min_exp
            or (
                cfg.entry_min_open_range_pct > 0.0
                and entry_range_pct < cfg.entry_min_open_range_pct
            )
        ):
            action = "DO_NOTHING"
            no_trade_p = max(float(probs[2]), 1.0 - prob_prof)
            rem = max(0.0, 1.0 - no_trade_p)
            dir_sum = max(float(probs[0] + probs[1]), 1e-9)
            out_probs = np.array(
                [float(probs[0]) / dir_sum * rem, float(probs[1]) / dir_sum * rem, no_trade_p],
                dtype=np.float64,
            )
            exp_ret = 0.0

        confidence = float(out_probs[ENTRY_CLASSES.index(action)])
        rec_sl = float(
            np.clip(
                max(fp_sl, est_risk * cfg.entry_est_risk_multiplier),
                cfg.entry_sl_min,
                cfg.entry_sl_max,
            )
        )
        rec_tp = float(
            np.clip(
                max(fp_tp, abs(exp_ret) * cfg.entry_exp_ret_tp_multiplier, rec_sl * cfg.entry_min_tp_sl_ratio),
                cfg.entry_tp_min,
                cfg.entry_tp_max,
            )
        )

        if action == "DO_NOTHING":
            rec_stake = 0.0
        else:
            kelly_scale = first_principles_kelly_multiplier(
                prob_profitable=prob_prof,
                expected_return=exp_ret,
                stop_loss=rec_sl,
                take_profit=rec_tp,
                atr_pct=atr,
                timeframe_mins=tf_mins,
                recent_drawdown=feats.get("prior_recent_drawdown", 0.0),
                cfg=cfg,
            )
            rec_stake = round(float(base_stake) * kelly_scale, 2)

        reasons = self._entry_reason_codes(feats, action, confidence, prob_prof)
        if (
            cfg.entry_min_open_range_pct > 0.0
            and entry_range_pct < cfg.entry_min_open_range_pct
        ):
            reasons.append("ENTRY_RANGE_PCT_BELOW_MIN")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        decision = EntryDecision(
            symbol=symbol,
            timeframe=timeframe,
            action=action,
            confidence=round(confidence, 4),
            probability_profitable=round(prob_prof, 4),
            expected_return=round(exp_ret, 5),
            estimated_risk=round(est_risk, 5),
            recommended_stake=rec_stake,
            recommended_leverage=float(max(1.0, default_leverage)),
            recommended_stop_loss=round(rec_sl, 4),
            recommended_take_profit=round(rec_tp, 4),
            entry_range_pct=entry_range_pct,
            model_name=self.model_name,
            model_version=self.model_version,
            feature_version=self.feature_version,
            reason_codes=reasons,
            action_probabilities={
                cls_name: round(float(out_probs[i]), 4) for i, cls_name in enumerate(ENTRY_CLASSES)
            },
            inference_latency_ms=round(latency_ms, 3),
        )
        return validate_entry_decision(decision)

    def evaluate_position(
        self,
        trade_id: str,
        symbol: str,
        ohlcv: Sequence[Sequence[float]],
        position_state: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> PositionDecision:
        """Run fast (<2ms) calibrated System 1 position-management evaluation."""
        t0 = time.perf_counter()
        vec, feats = build_position_vector(ohlcv, position_state, context)
        X = vec.reshape(1, -1)

        logits = self._pos_raw_logits(X)
        probs = _softmax(logits, self.pos_temp)[0]
        idx = int(np.argmax(probs))
        action: PositionAction = POSITION_CLASSES[idx]
        confidence = float(probs[idx])
        rem_ret = float(self.pos_rem_ret_reg.predict(X)[0])

        cfg = self._get_physics_config()
        atr = max(feats.get("atr_pct_14", 0.008), 0.003)
        tf_mins = max(feats.get("timeframe_mins", 15.0), 1.0)
        elapsed_hr = max(feats.get("elapsed_minutes", 30.0) / 60.0, 0.25)
        rem_horizon_hr = max(
            cfg.pos_min_horizon_hr,
            cfg.pos_base_horizon_hr - cfg.pos_elapsed_decay_rate * elapsed_hr,
        )
        fp_sl, fp_tp = first_principles_excursion_bounds(
            atr_pct=atr, timeframe_mins=tf_mins, horizon_hr=rem_horizon_hr, cfg=cfg
        )
        upnl = feats.get("unrealized_pnl_pct", 0.0)
        cur_stop = max(feats.get("dist_to_stop_pct", 0.02), cfg.pos_sl_min)
        if upnl > cfg.pos_profit_trail_threshold:
            rec_sl = float(
                np.clip(
                    min(cur_stop, cfg.pos_profit_trail_sl_factor * fp_sl),
                    cfg.pos_profit_trail_sl_min,
                    cfg.pos_profit_trail_sl_max,
                )
            )
        else:
            rec_sl = float(
                np.clip(
                    max(cur_stop * cfg.pos_cur_stop_decay, fp_sl),
                    cfg.pos_sl_min,
                    cfg.pos_sl_max,
                )
            )
        rec_tp = float(
            np.clip(
                max(fp_tp, abs(rem_ret) * cfg.pos_rem_ret_tp_multiplier, cfg.pos_tp_floor),
                cfg.pos_tp_min,
                cfg.pos_tp_max,
            )
        )

        reasons: list[str] = []
        if action == "HOLD":
            reasons.append("TREND_REMAINS_VALID")
            if feats.get("dist_to_stop_pct", 0.02) > 0.01:
                reasons.append("RISK_WITHIN_LIMITS")
        elif action == "EXIT":
            if feats.get("mfe_giveback_pct", 0) > 0.01:
                reasons.append("MFE_GIVEBACK_PROTECTION")
            if feats.get("unrealized_pnl_pct", 0) < -0.015:
                reasons.append("ADVERSE_MOMENTUM_EXIT")
            if not reasons:
                reasons.append("NEGATIVE_REMAINING_EDGE")
        elif action == "REDUCE_POSITION":
            reasons.append("LOCK_PARTIAL_PROFIT")
        else:
            reasons.append("STRONG_CONTINUATION_CONFIRMATION")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = PositionDecision(
            trade_id=str(trade_id),
            symbol=symbol,
            action=action,
            confidence=round(confidence, 4),
            expected_remaining_return=round(rem_ret, 5),
            recommended_stop_loss=round(rec_sl, 4),
            recommended_take_profit=round(rec_tp, 4),
            model_name=self.model_name,
            model_version=self.model_version,
            feature_version=self.feature_version,
            reason_codes=reasons,
            action_probabilities={
                cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(POSITION_CLASSES)
            },
            inference_latency_ms=round(latency_ms, 3),
        )
        return validate_position_decision(decision)

    def save(self, model_dir: str | Path) -> Path:
        out = Path(model_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "feature_version": self.feature_version,
            "entry_classes": ENTRY_CLASSES,
            "position_classes": POSITION_CLASSES,
            "entry_features": ENTRY_FEATURE_NAMES,
            "position_features": POSITION_FEATURE_NAMES,
            "entry_temp": self.entry_temp,
            "pos_temp": self.pos_temp,
            "entry_conf_threshold": self.entry_conf_threshold,
            "entry_min_prob_profitable": self.entry_min_prob_profitable,
            "entry_min_expected_return": self.entry_min_expected_return,
            "metadata": self.metadata,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with open(out / "artifact.pkl", "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return out

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        physics_config_path: str | Path | None = None,
    ) -> "SystemOneTraderModel":
        p = Path(model_dir)
        with open(p / "artifact.pkl", "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SystemOneTraderModel, got {type(obj)}")
        # Always load latest runtime overrides from config/physics.yaml (or custom path)
        obj.physics_config_path = Path(physics_config_path) if physics_config_path else None
        obj.physics_config = load_physics_config(obj.physics_config_path)
        # Record the file stamp so a later edit is detected and reloaded.
        try:
            obj._physics_config_stamp = obj._physics_config_file().stat().st_mtime_ns
        except OSError:
            obj._physics_config_stamp = None
        # Warm Cython/OpenMP kernels once on load so live tick inference stays <5ms
        if obj.entry_gbdt is not None and obj.entry_mean is not None:
            z_e = np.zeros((1, len(obj.entry_mean)), dtype=np.float64)
            obj._entry_raw_logits(z_e)
            obj.entry_ret_reg.predict(z_e)
            obj.entry_risk_reg.predict(z_e)
        if obj.pos_gbdt is not None and obj.pos_mean is not None:
            z_p = np.zeros((1, len(obj.pos_mean)), dtype=np.float64)
            obj._pos_raw_logits(z_p)
            obj.pos_rem_ret_reg.predict(z_p)
        return obj
