"""Kill switch implementation (Spec §5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class KillSwitchState:
    active: bool = False
    reason: str | None = None
    activated_at: str | None = None
    activated_by: str | None = None
    cancelled_order_ids: list[str] = field(default_factory=list)


class KillSwitch:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._state = KillSwitchState()

    @property
    def state(self) -> KillSwitchState:
        return self._state

    def activate(self, reason: str, actor: str = "operator") -> KillSwitchState:
        if not self.enabled:
            raise RuntimeError("kill switch is disabled in configuration")
        if self._state.active:
            return self._state
        self._state = KillSwitchState(
            active=True,
            reason=reason,
            activated_at=datetime.now(timezone.utc).isoformat(),
            activated_by=actor,
        )
        return self._state

    def deactivate(self, confirm: bool) -> KillSwitchState:
        if not confirm:
            raise RuntimeError("deactivation requires explicit confirmation")
        if not self._state.active:
            return self._state
        self._state = KillSwitchState()
        return self._state

    def record_cancelled(self, order_id: str) -> None:
        self._state.cancelled_order_ids.append(order_id)


__all__ = ["KillSwitch", "KillSwitchState"]