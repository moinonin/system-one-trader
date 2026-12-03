"""Risk management layer (Spec §5)."""
from system1.risk.engine import REASON_MAP, RiskAssessment, RiskEngine, RiskLimits
from system1.risk.exposure import (
    available_balance,
    compute_equity,
    consecutive_losses,
    current_drawdown,
    daily_loss,
    pair_exposure,
)
from system1.risk.kill_switch import KillSwitch, KillSwitchState
from system1.risk.state import (
    KILL_SWITCH_KEY,
    RISK_LIMITS_KEY,
    RISK_LIMITS_OVERRIDES_KEY,
    kill_switch_payload,
    limits_override_fields,
    load_kill_switch,
    load_limits,
    save_kill_switch,
    save_limits,
)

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
    "RiskAssessment",
    "RiskEngine",
    "RiskLimits",
    "available_balance",
    "compute_equity",
    "consecutive_losses",
    "current_drawdown",
    "daily_loss",
    "pair_exposure",
]