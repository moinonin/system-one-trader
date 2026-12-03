"""TypeSafe Jev (`jev-latest`) System 1 teacher client for offline distillation."""
from __future__ import annotations

import os
from typing import Any

import httpx


ENTRY_QUESTIONS: dict[str, dict[str, Any]] = {
    "entry_action": {
        "type": "choice",
        "instructions": (
            "Given the point-in-time OHLCV momentum, volatility, volume imbalance, and "
            "prior pair/direction track record, choose the optimal perpetual futures entry action."
        ),
        "criteria": {
            "GO_LONG": "Clear upward momentum/mean-reversion edge with controlled volatility and favorable risk-reward.",
            "GO_SHORT": "Clear downward momentum/breakdown edge with controlled volatility and favorable risk-reward.",
            "DO_NOTHING": "Choppy/noisy regime, excessive volatility, consecutive losses, pairlocks, or edge smaller than fees.",
        },
    },
    "is_profitable": {
        "type": "noul",
        "instructions": "If a directional trade is opened right now, will net profit after fees and slippage be positive?",
        "criteria": {
            "true": "Setup has high probability of positive net return.",
            "false": "Setup is likely to lose to noise, reversal, or transaction costs.",
        },
    },
}

POSITION_QUESTIONS: dict[str, dict[str, Any]] = {
    "position_action": {
        "type": "choice",
        "instructions": (
            "Given an open perpetual futures position, its unrealized PnL, MFE/MAE excursion, "
            "elapsed time, distance to stop, and current candle momentum, select the best position management action."
        ),
        "criteria": {
            "HOLD": "Thesis and momentum remain intact and risk stays comfortably inside stop bounds.",
            "EXIT": "Thesis invalidated, sharp MFE giveback, adverse momentum reversal, or stale decaying trade.",
            "REDUCE_POSITION": "Substantial unrealized gain with rising volatility or weakening momentum — lock partial profit.",
            "INCREASE_POSITION": "Strong trend confirmation in trade direction with healthy unrealized cushion and low drawdown.",
        },
    },
    "keep_holding_profitable": {
        "type": "noul",
        "instructions": "Will continuing to hold this position from the current price add positive incremental return?",
        "criteria": {
            "true": "Remaining expected return from holding is positive.",
            "false": "Remaining expected return is negative; exiting or reducing preserves capital.",
        },
    },
}


class JevTeacherClient:
    """Batched HTTP client for TypeSafe `/v1/systemone` (`jev-latest`)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "jev-latest",
        timeout: float = 15.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("TYPESAFE_API_KEY") or "").strip()
        self.base_url = (base_url or os.environ.get("SYSTEMONE_BASE_URL") or "https://api.typesafe.ai").rstrip("/")
        self.model = model
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _query(self, state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any] | None:
        if not self.api_key:
            return None
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/v1/systemone",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model, "state": state, "questions": questions},
                )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, dict) or "answers" not in data:
                return None
            return data
        except (httpx.HTTPError, ValueError, TypeError):
            return None

    def label_entry_state(self, state: dict[str, Any]) -> dict[str, Any] | None:
        res = self._query(state, ENTRY_QUESTIONS)
        if not res:
            return None
        ans = res["answers"]
        act = ans.get("entry_action", {})
        probs = act.get("probabilities") or {}
        p_vec = [
            float(probs.get("GO_LONG", 0.15)),
            float(probs.get("GO_SHORT", 0.15)),
            float(probs.get("DO_NOTHING", 0.70)),
        ]
        s = sum(p_vec) or 1.0
        p_vec = [x / s for x in p_vec]
        return {
            "teacher_model": res.get("model", self.model),
            "choice": act.get("choice", "DO_NOTHING"),
            "confidence": float(act.get("confidence", max(p_vec))),
            "probs": {"GO_LONG": p_vec[0], "GO_SHORT": p_vec[1], "DO_NOTHING": p_vec[2]},
            "p_profitable": float(ans.get("is_profitable", {}).get("noul", 0.45)),
        }

    def label_position_state(self, state: dict[str, Any]) -> dict[str, Any] | None:
        res = self._query(state, POSITION_QUESTIONS)
        if not res:
            return None
        ans = res["answers"]
        act = ans.get("position_action", {})
        probs = act.get("probabilities") or {}
        keys = ["HOLD", "EXIT", "REDUCE_POSITION", "INCREASE_POSITION"]
        p_vec = [float(probs.get(k, 0.25)) for k in keys]
        s = sum(p_vec) or 1.0
        p_vec = [x / s for x in p_vec]
        return {
            "teacher_model": res.get("model", self.model),
            "choice": act.get("choice", "HOLD"),
            "confidence": float(act.get("confidence", max(p_vec))),
            "probs": dict(zip(keys, p_vec)),
            "p_keep_holding": float(ans.get("keep_holding_profitable", {}).get("noul", 0.50)),
        }
