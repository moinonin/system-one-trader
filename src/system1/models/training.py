"""Model training pipeline (Spec §10.1, §10.2). Training is never automatic."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from system1.features.builder import FeatureBuilder
from system1.models.artifacts import sha256_file


class TrainingError(RuntimeError):
    pass


@dataclass
class Dataset:
    kind: str
    X: np.ndarray
    soft_probs: np.ndarray
    hard_y: np.ndarray
    realized_ret: np.ndarray
    realized_risk: np.ndarray
    profitable: np.ndarray
    timestamps: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.X.shape[0])


@dataclass
class TrainingResult:
    model_dir: str
    metrics: dict[str, Any]
    dataset_size: int
    artifact_checksum: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_dir": self.model_dir,
            "metrics": self.metrics,
            "dataset_size": self.dataset_size,
            "artifact_checksum": self.artifact_checksum,
        }


_FEE = 0.0012
_CLASSES = ["GO_LONG", "GO_SHORT", "DO_NOTHING"]


def build_market_dataset(
    ohlcv: Sequence[Sequence[float]],
    *,
    timeframe: str = "15m",
    horizon_bars: int = 4,
    min_history: int = 25,
    fee: float = _FEE,
) -> Dataset:
    """Causal market-level dataset: features at t, outcome over (t, t+h]."""
    rows = sorted(([float(v) for v in row[:6]] for row in ohlcv), key=lambda r: r[0])
    if len(rows) < min_history + horizon_bars + 10:
        raise TrainingError(
            f"need at least {min_history + horizon_bars + 10} candles, got {len(rows)}"
        )
    builder = FeatureBuilder()
    names = builder.build_entry(rows[: min_history + 1]).names
    X: list[list[float]] = []
    soft: list[list[float]] = []
    hard: list[int] = []
    rets: list[float] = []
    risks: list[float] = []
    profitable: list[int] = []
    stamps: list[int] = []

    for i in range(min_history, len(rows) - horizon_bars):
        features = builder.build_entry(rows[: i + 1])
        close = rows[i][4]
        future = rows[i + horizon_bars][4]
        forward = future / close - 1.0 if close else 0.0
        window = rows[i + 1 : i + 1 + horizon_bars]
        if forward > fee:
            label = 0
        elif forward < -fee:
            label = 1
        else:
            label = 2
        if label == 0:
            adverse = max(0.0, (close - min(r[3] for r in window)) / close)
            prof = 1 if forward > fee else 0
        elif label == 1:
            adverse = max(0.0, (max(r[2] for r in window) - close) / close)
            prof = 1 if forward < -fee else 0
        else:
            adverse = (max(r[2] for r in window) - min(r[3] for r in window)) / close
            prof = 0
        probs = [0.05, 0.05, 0.90]
        probs[label] = 0.90
        remainder = (1.0 - 0.90) / 2.0
        for k in range(3):
            if k != label:
                probs[k] = remainder
        X.append(features.values)
        soft.append(probs)
        hard.append(label)
        rets.append(forward)
        risks.append(adverse)
        profitable.append(prof)
        stamps.append(int(rows[i][0]))

    return Dataset(
        kind="market-level",
        X=np.asarray(X, dtype=np.float64),
        soft_probs=np.asarray(soft, dtype=np.float64),
        hard_y=np.asarray(hard, dtype=np.int64),
        realized_ret=np.asarray(rets, dtype=np.float64),
        realized_risk=np.asarray(risks, dtype=np.float64),
        profitable=np.asarray(profitable, dtype=np.int64),
        timestamps=stamps,
    )


def build_trade_dataset(trades: Sequence[Any]) -> list[dict[str, Any]]:
    """Trade-level records for the legacy/import path; never used for entry features."""
    return [
        {
            "trade_id": getattr(t, "id", None),
            "symbol": getattr(t, "symbol", None),
            "side": getattr(t, "side", None),
            "profit": float(getattr(t, "realized_profit", 0) or 0),
            "fees": float(getattr(t, "fees", 0) or 0),
            "open_date": getattr(t, "open_date", None),
            "close_date": getattr(t, "close_date", None),
            "timeframe": getattr(t, "timeframe", None),
        }
        for t in trades
    ]


def _split(dataset: Dataset, train_frac: float = 0.6, val_frac: float = 0.2):
    n = len(dataset)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    if train_end < 20 or val_end - train_end < 5 or n - val_end < 5:
        raise TrainingError(f"dataset too small for chronological split: {n} rows")

    def part(start: int, end: int) -> Dataset:
        return Dataset(
            kind=dataset.kind,
            X=dataset.X[start:end],
            soft_probs=dataset.soft_probs[start:end],
            hard_y=dataset.hard_y[start:end],
            realized_ret=dataset.realized_ret[start:end],
            realized_risk=dataset.realized_risk[start:end],
            profitable=dataset.profitable[start:end],
            timestamps=dataset.timestamps[start:end],
        )

    return part(0, train_end), part(train_end, val_end), part(val_end, n)


def _ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    total = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def _build_position_dataset(
    dataset: Dataset, *, timeframe: str, fee: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive a position-management dataset from the market-level dataset.

    Each row is a hypothetical open position at entry time; labels describe what
    the Position Head should do given the realised forward path.
    """
    from trader_s1.features import POSITION_ONLY_FEATURE_NAMES
    from system1.market_data.timeframes import timeframe_to_ms

    directional = dataset.hard_y != 2
    if int(directional.sum()) < 40:
        # Too few clean directional examples: use every row with the sign of
        # the realised forward return instead of dropping the head entirely.
        selected = np.ones(len(dataset), dtype=bool)
        sides = (dataset.realized_ret >= 0).astype(np.int64)
    else:
        selected = directional
        sides = (dataset.hard_y[selected] == 1).astype(np.int64)

    entry_X = dataset.X[selected]
    returns = dataset.realized_ret[selected]
    signed = np.where(sides == 1, -returns, returns)
    risks = dataset.realized_risk[selected]

    minutes = timeframe_to_ms(timeframe) / 60_000.0
    n = len(entry_X)
    extra = np.column_stack(
        [
            sides.astype(np.float64),  # is_short
            np.zeros(n),  # unrealized_pnl_pct
            np.maximum(signed, 0.0),  # mfe_pct
            np.maximum(-signed, 0.0),  # mae_pct
            np.zeros(n),  # mfe_giveback_pct
            np.zeros(n),  # elapsed_minutes
            np.zeros(n),  # elapsed_bars
            np.full(n, 0.02),  # dist_to_stop_pct
            np.ones(n),  # leverage
            np.full(n, 2.0),  # entry_slippage_bps
            np.ones(n),  # partial_fill_ratio
        ]
    )
    X = np.concatenate([entry_X, extra], axis=1)
    assert X.shape[1] == len(POSITION_ONLY_FEATURE_NAMES) + entry_X.shape[1]
    assert minutes  # timeframes are validated by the feature builder

    labels = np.full(n, 2, dtype=np.int64)  # default REDUCE_POSITION
    labels[signed < -fee] = 1  # EXIT
    labels[(signed >= -fee) & (signed <= fee)] = 2  # REDUCE_POSITION
    labels[signed > fee] = 0  # HOLD
    labels[signed > 3.0 * fee] = 3  # INCREASE_POSITION

    soft = np.full((n, 4), 0.1, dtype=np.float64)
    soft[np.arange(n), labels] = 0.7
    soft /= soft.sum(axis=1, keepdims=True)
    remaining = signed - risks * 0.0  # realised remaining return over the horizon
    return X, soft, labels, remaining


def _split_position(
    X: np.ndarray,
    soft: np.ndarray,
    labels: np.ndarray,
    remaining: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
):
    n = len(X)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        (X[:train_end], soft[:train_end], labels[:train_end], remaining[:train_end]),
        (X[train_end:val_end], soft[train_end:val_end], labels[train_end:val_end], remaining[train_end:val_end]),
        (X[val_end:], labels[val_end:], remaining[val_end:]),
    )


def train_market_model(
    ohlcv: Sequence[Sequence[float]],
    *,
    timeframe: str = "15m",
    horizon_bars: int = 4,
    output_dir: str | Path | None = None,
    model_name: str = "system1",
    progress: Callable[[str], None] | None = None,
    seed: int = 42,
) -> TrainingResult:
    np.random.seed(seed)
    notify = progress or (lambda _msg: None)
    notify("building market-level dataset")
    dataset = build_market_dataset(ohlcv, timeframe=timeframe, horizon_bars=horizon_bars)
    notify(f"dataset: {len(dataset)} rows")

    train, val, test = _split(dataset)
    from trader_s1.model import SystemOneTraderModel, _softmax

    model = SystemOneTraderModel()
    notify("training entry head")
    calibration = model.fit_entry(
        train.X,
        train.soft_probs,
        train.hard_y,
        train.realized_ret,
        train.realized_risk,
        train.profitable,
        val.X,
        val.hard_y,
        val.realized_ret,
        val.profitable,
        np.where(val.hard_y == 0, 1.0, -1.0),
    )

    logits = model._entry_raw_logits(test.X)
    probs = _softmax(logits, model.entry_temp)
    pred = probs.argmax(axis=1)
    accuracy = float((pred == test.hard_y).mean())
    direction_mask = test.hard_y != 2
    directional_accuracy = (
        float((pred[direction_mask] == test.hard_y[direction_mask]).mean())
        if direction_mask.any()
        else 0.0
    )
    ece = _ece(probs, test.hard_y)
    taken = pred != 2
    # Profitability is side-aware: a short wins when the forward return is negative.
    wins = np.where(
        pred == 1,
        test.realized_ret < -_FEE,
        test.realized_ret > _FEE,
    )
    win_rate = float(wins[taken].mean()) if taken.any() else 0.0

    notify("training position head")
    pos_X, pos_soft, pos_labels, pos_remaining = _build_position_dataset(
        dataset, timeframe=timeframe, fee=_FEE
    )
    (pos_tr_X, pos_tr_soft, pos_tr_y, pos_tr_rem), (
        pos_val_X,
        _pos_val_soft,
        pos_val_y,
        _pos_val_rem,
    ), _ = _split_position(pos_X, pos_soft, pos_labels, pos_remaining)
    position_calibration: dict[str, float] = {}
    if (
        len(pos_tr_X) >= 30
        and len(pos_val_X) >= 5
        and np.unique(pos_tr_y).size >= 2
        and np.unique(pos_val_y).size >= 2
    ):
        position_calibration = model.fit_position(
            pos_tr_X, pos_tr_soft, pos_tr_y, pos_tr_rem, pos_val_X, pos_val_y
        )
    else:
        position_calibration = {"position_trained": 0.0, "position_rows": float(len(pos_X))}

    metrics = {
        **calibration,
        **position_calibration,
        "position_rows": int(len(pos_X)),
        "test_accuracy": round(accuracy, 4),
        "test_directional_accuracy": round(directional_accuracy, 4),
        "test_ece": round(ece, 4),
        "test_trade_win_rate": round(win_rate, 4),
        "test_trades": int(taken.sum()),
        "genesis": "market-level causal dataset",
        "trained_at": int(time.time()),
    }

    root = Path(output_dir) if output_dir else Path("models") / f"{model_name}-{metrics['trained_at']}"
    root.mkdir(parents=True, exist_ok=True)
    notify(f"saving artifact to {root}")
    model.save(root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["metrics"] = metrics
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    checksum = sha256_file(root / "artifact.pkl")
    return TrainingResult(
        model_dir=str(root),
        metrics=metrics,
        dataset_size=len(dataset),
        artifact_checksum=checksum,
    )


__all__ = [
    "Dataset",
    "TrainingError",
    "TrainingResult",
    "build_market_dataset",
    "build_trade_dataset",
    "train_market_model",
]
