from __future__ import annotations

import time

from ..schemas import AgentState
from ..utils.text import has_citation

DISCLAIMER = "This is not financial advice."

# Intents that are expected to lean on fetched data.
DATA_INTENTS = {"live_data", "multi_step", "document"}


def _confidence(state: AgentState) -> float:
    """Confidence = did the answer survive grounding, and was it cited?

    - verified + cited        -> high   (grounded, traceable)
    - verified, not cited     -> medium (plausible but unattributed)
    - failed verification     -> low
    - a data-backed answer with no data AND no citations is the worst case.
    """
    v = state.get("verification") or {}
    grounded = v.get("ok") and not v.get("unsupported") and has_citation(state.get("answer") or "")

    if grounded:
        conf = 0.9
    elif v.get("ok"):
        conf = 0.7
    else:
        conf = 0.6

    if state.get("intent") in DATA_INTENTS and not state.get("market_data") and not grounded:
        conf = 0.3

    return round(conf, 2)


def output_guardrails_node(state: AgentState):
    answer = (state.get("answer") or "").strip()

    if DISCLAIMER not in answer:
        answer = answer.rstrip() + "\n\n" + DISCLAIMER

    conf = _confidence(state)

    # Evidence base: every ticker we actually fetched (covers all plan steps,
    # since `tickers` only holds the latest one) plus the news sources used.
    cites = []
    for t in state.get("market_data") or {}:
        cites.append(f"yfinance:{t}")
    for t in state.get("tickers") or []:
        cites.append(f"yfinance:{t}")
    for n in (state.get("news") or [])[:5]:
        if n.get("publisher"):
            cites.append(f"news:{n['publisher']}")
    cites = list(dict.fromkeys(cites))

    return {
        "answer": answer,
        "citations": cites,
        "confidence": round(conf, 2),
        "trace": [{"node": "output_guardrails",
                   "confidence": round(conf, 2),
                   "citations": len(cites),
                   "t": round(time.time(), 3)}],
    }