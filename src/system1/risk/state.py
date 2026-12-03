"""Persisted risk-control state shared by the CLI and the trading loop.

The process-local :class:`KillSwitch` is not enough: ``s1 risk halt`` runs in a
different process from the trading loop.  These helpers round-trip the state
through ``system_config`` so a halt/config change is visible to every process.
"""
from __future__ import annotations

from typing import Any

from system1.persistence.database import Database
from system1.persistence.repositories.config_repository import ConfigRepository
from system1.risk.engine import RiskLimits
from system1.risk.kill_switch import KillSwitch, KillSwitchState

KILL_SWITCH_KEY = "risk.kill_switch"
RISK_LIMITS_KEY = "risk.limits"
# Sub-key holding the names of the limit fields the operator explicitly set
# through ``s1 risk configure``.  Only those fields override the YAML profile;
# every other field keeps following ``config/default.yaml`` so editing YAML
# is never silently ignored.
RISK_LIMITS_OVERRIDES_KEY = "risk.limits.overrides"


def kill_switch_payload(state: KillSwitchState | None) -> dict[str, Any]:
    state = state or KillSwitchState()
    return {
        "active": state.active,
        "reason": state.reason,
        "activated_at": state.activated_at,
        "activated_by": state.activated_by,
        "cancelled_order_ids": list(state.cancelled_order_ids),
    }


def load_kill_switch(database: Database, *, enabled: bool = True) -> KillSwitch:
    kill_switch = KillSwitch(enabled)
    with database.session() as session:
        payload = ConfigRepository(session).get(KILL_SWITCH_KEY) or {}
    if payload.get("active"):
        kill_switch.activate(
            str(payload.get("reason") or "persisted operator halt"),
            actor=str(payload.get("activated_by") or "operator"),
        )
        # Preserve the original activation timestamp from the other process.
        kill_switch.state.activated_at = payload.get("activated_at") or kill_switch.state.activated_at
        kill_switch.state.cancelled_order_ids = list(payload.get("cancelled_order_ids") or [])
    return kill_switch


def save_kill_switch(database: Database, kill_switch: KillSwitch) -> dict[str, Any]:
    payload = kill_switch_payload(kill_switch.state)
    with database.session() as session:
        ConfigRepository(session).set(KILL_SWITCH_KEY, payload)
    return payload


def load_limits(database: Database, fallback: RiskLimits) -> RiskLimits:
    """Merge persisted operator overrides onto the YAML-derived ``fallback``.

    Only the fields recorded in ``system_config['risk.limits.overrides']`` are
    taken from the database.  That set is written by ``s1 risk configure`` and
    records exactly which knobs the operator touched, so a field nobody
    configured keeps following ``config/default.yaml``.
    """
    with database.session() as session:
        repo = ConfigRepository(session)
        payload = repo.get(RISK_LIMITS_KEY)
        overrides = repo.get(RISK_LIMITS_OVERRIDES_KEY)
    if not payload:
        return fallback
    try:
        stored = RiskLimits(**payload)
    except (TypeError, ValueError):
        return fallback

    if isinstance(overrides, dict):
        override_fields = set(overrides.get("fields") or [])
    elif isinstance(overrides, list):
        # Tolerate a plain list of field names.
        override_fields = {str(name) for name in overrides}
    else:
        # No override ledger: the stored row is authoritative (legacy rows
        # written before the ledger existed keep their previous behaviour).
        override_fields = set(RiskLimits.model_fields)

    known = set(RiskLimits.model_fields)
    override_fields &= known
    if not override_fields:
        return fallback

    base = fallback.model_dump()
    stored_dump = stored.model_dump()
    for name in override_fields:
        base[name] = stored_dump[name]
    try:
        return RiskLimits(**base)
    except (TypeError, ValueError):
        return fallback


def save_limits(
    database: Database, limits: RiskLimits, *, override_fields: set[str] | None = None
) -> dict[str, Any]:
    """Persist ``limits`` and the set of explicitly overridden field names."""
    payload = limits.model_dump(mode="json")
    known = set(RiskLimits.model_fields)
    fields = sorted((set(override_fields) if override_fields is not None else known) & known)
    with database.session() as session:
        repo = ConfigRepository(session)
        repo.set(RISK_LIMITS_KEY, payload)
        repo.set(RISK_LIMITS_OVERRIDES_KEY, {"fields": fields})
    return payload


def limits_override_fields(database: Database) -> list[str]:
    """Return the limit fields currently pinned by the operator."""
    with database.session() as session:
        overrides = ConfigRepository(session).get(RISK_LIMITS_OVERRIDES_KEY)
    if isinstance(overrides, dict):
        fields = overrides.get("fields") or []
    elif isinstance(overrides, list):
        fields = overrides
    else:
        return []
    known = set(RiskLimits.model_fields)
    return sorted({str(name) for name in fields} & known)


__all__ = [
    "KILL_SWITCH_KEY",
    "REASON_MAP",
    "RISK_LIMITS_KEY",
    "RISK_LIMITS_OVERRIDES_KEY",
    "KillSwitch",
    "KillSwitchState",
    "kill_switch_payload",
    "limits_override_fields",
    "load_kill_switch",
    "load_limits",
    "save_kill_switch",
    "save_limits",
]
