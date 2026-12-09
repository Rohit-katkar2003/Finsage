from __future__ import annotations

import time

from ..schemas import AgentState
from ..service import load_risk_profile, save_risk_profile

_VALID = {"conservative", "moderate", "aggressive"}

# Lowest priority: only used when the user has never set a profile.
_DEFAULTS = {"level": "moderate", "goal": "long-term growth", "horizon_years": 5}


def risk_profiler_node(state: AgentState):
    """Resolve a risk profile as: defaults < persisted < this request.

    The profile is written back only when `risk_profile_set` is truthy, so a
    caller passing the framework default does not overwrite a preference the
    user chose earlier.
    """
    user_id = state.get("user_id") or "anon"

    profile = dict(_DEFAULTS)
    profile.update(load_risk_profile(user_id) or {})
    profile.update({k: v for k, v in (state.get("risk_profile") or {}).items() if v})

    level = (profile.get("level") or "moderate").lower()
    if level not in _VALID:
        level = "moderate"
    profile["level"] = level
    profile.setdefault("goal", "long-term growth")
    profile.setdefault("horizon_years", 5)

    persisted = False
    if state.get("risk_profile_set"):
        save_risk_profile(user_id, profile)
        persisted = True

    return {
        "risk_profile": profile,
        "trace": [{"node": "risk_profiler", "level": level,
                   "persisted": persisted,
                   "t": round(time.time(), 3)}],
    }
