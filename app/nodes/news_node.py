from __future__ import annotations

import time

from ..schemas import AgentState
from ..tools import fetch_news


def news_node(state: AgentState):
    tickers = state.get("tickers") or []
    # step_query is set only during a multi_step pass, so news follow the
    # current sub-step while rewritten_query still holds the full question.
    query = state.get("step_query") or state.get("rewritten_query") or state.get("query") or ""
    news = fetch_news(tickers, query=query, limit_per=6)
    return {
        "news": news,
        "trace": [{"node": "news", "n": len(news), "t": round(time.time(), 3)}],
    }