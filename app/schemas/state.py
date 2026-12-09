import operator
from typing import Annotated, Literal, TypedDict

Intent = Literal["conceptual", "live_data", "document", "multi_step"]
RiskLevel = Literal["conservative", "moderate", "aggressive"]


def merge_dicts(left: dict, right: dict) -> dict:
    """Merge node output over existing state, keeping earlier tickers."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


def merge_news(left: list[dict], right: list[dict]) -> list[dict]:
    """Accumulate news across plan steps, de-duping by url then title."""
    out: list[dict] = []
    seen: set[str] = set()
    for n in list(left or []) + list(right or []):
        key = (n.get("url") or n.get("title") or "").strip().lower()
        if key:
            if key in seen:
                continue
            seen.add(key)
        out.append(n)
    return out


class AgentState(TypedDict, total=False):
    # ---- input ----
    input_query: str
    query: str                     # sanitized query after guardrails
    rewritten_query: str           # after Query Rewriter

    # ---- session ----
    session_id: str
    user_id: str
    history: Annotated[list[dict], operator.add]
    risk_profile: dict             # {"level": "conservative", "goal": "long-term"}
    risk_profile_set: bool         # True -> persist the resolved profile
    feedback_rating: int           # optional user rating for this turn

    # ---- routing ----
    intent: Intent
    tickers: list[str]

    # ---- plan-then-execute (multi_step only) ----
    plan: list[dict]               # [{"goal": "...", "tickers": ["AAPL"]}]
    plan_step: dict | None         # step currently being executed
    plan_index: int
    plan_exhausted: bool           # no steps left -> head to generate
    step_query: str                # current step goal, used for data fetches

    # ---- guardrails ----
    blocked: bool
    block_reason: str

    # ---- tool outputs ----
    market_data: Annotated[dict, merge_dicts]     # {ticker: {...}}
    news: Annotated[list[dict], merge_news]
    sentiment: dict            # {"overall": "positive", "score": 0.4, "items": [...]}
    metrics: dict              # calculated numbers per ticker
    plan_results: Annotated[list[str], operator.add]

    # ---- generation ----
    answer: str
    citations: list[str]
    confidence: float
    verification: dict         # {"ok": bool, "unsupported": [...], "notes": "..."}
    attempts: int

    # ---- control ----
    retries: int
    started_at: float
    trace: Annotated[list[dict], operator.add]
