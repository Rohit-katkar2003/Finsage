from __future__ import annotations

import logging
import time

from ..schemas import AgentState
from ..service import record_feedback, save_turn

log = logging.getLogger(__name__)


def memory_save_node(state: AgentState):
    """Persist the turn, and the user's rating of it if one was supplied."""
    session_id = state.get("session_id", "default")
    query = state.get("query", "")

    try:
        save_turn(
            session_id=session_id,
            user_id=state.get("user_id", "anon"),
            query=query,
            answer=state.get("answer", ""),
            intent=state.get("intent", ""),
            tickers=state.get("tickers", []) or [],
        )
        ok = True
    except Exception:
        log.exception("memory_save failed")
        ok = False

    rating = state.get("feedback_rating")
    if rating:
        try:
            record_feedback(session_id, query, int(rating))
        except Exception:
            log.exception("record_feedback failed")

    return {"trace": [{"node": "memory_save", "ok": ok,
                       "t": round(time.time(), 3)}]}
