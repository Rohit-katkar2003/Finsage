from __future__ import annotations

import json
import logging
import time

from ..client import LLMClient
from ..schemas import AgentState

log = logging.getLogger(__name__)

CLIENT = LLMClient()

# Hard cap so a chatty planner cannot turn one query into a dozen fetches.
MAX_STEPS = 3

PLANNER_PROMPT = """You break a multi-part finance question into an ordered list of
concrete research steps for an agent that can fetch market data, news and
sentiment for Yahoo Finance tickers.

Rules:
- Only split when the question genuinely asks for more than one thing.
  One company and one aspect is one step, not several.
- Each step has a goal the agent can act on, plus zero or more tickers.
- Tickers must be Yahoo Finance symbols. Never invent a company that is not
  named in the question.
- Return at most 3 steps.
- Return ONLY JSON:
  {"steps": [{"goal": "...", "tickers": ["AAPL"]}, {"goal": "...", "tickers": []}]}"""


def _extract_plan(raw: str) -> list[dict]:
    data = json.loads(
        raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    )
    steps: list[dict] = []
    for step in (data.get("steps") or [])[:MAX_STEPS]:
        goal = (step.get("goal") or "").strip()
        tickers = [t.upper() for t in (step.get("tickers") or []) if str(t).strip()][:3]
        if goal:
            steps.append({"goal": goal, "tickers": tickers})
    return steps


def planner_node(state: AgentState):
    """Advance the multi-step plan by one step.

    Builds the plan on the first call, then yields the next step. When the
    plan is exhausted it sets `plan_exhausted`, which sends the graph to
    `generate` rather than looping. Any planning failure yields an empty plan
    so multi_step degrades to the single-pass path.
    """
    intent = state.get("intent")
    plan = list(state.get("plan") or [])
    index = state.get("plan_index", 0)

    if intent == "multi_step" and not plan:
        query = state.get("rewritten_query") or state.get("query") or ""
        try:
            raw = CLIENT.generate(
                messages=[
                    {"role": "system", "content": PLANNER_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0,
                max_tokens=400,
            )
            plan = _extract_plan(raw)
        except Exception as e:
            log.warning("planner failed, using single pass: %s", e)
            plan = []

    step = None
    if intent == "multi_step" and index < len(plan):
        step = plan[index]

    next_index = index + 1 if step is not None else index

    # True means "no steps left after the one just dispatched", which is what
    # after_data_route keys on. Without the current step being counted in, the
    # planner would be entered a third time purely to notice it was empty.
    exhausted = next_index >= len(plan) if intent == "multi_step" else True

    return {
        "plan": plan,
        "plan_step": step,
        "plan_index": next_index,
        "plan_exhausted": exhausted,
        # The step goal drives this pass of data fetches; the original
        # question stays in rewritten_query so the final answer covers the
        # whole query, not just the last sub-step.
        "step_query": step["goal"] if step else state.get("step_query"),
        "tickers": (step or {}).get("tickers") or state.get("tickers") or [],
        "trace": [{"node": "planner", "index": index,
                   "steps": len(plan),
                   "goal": (step or {}).get("goal"),
                   "t": round(time.time(), 3)}],
    }
