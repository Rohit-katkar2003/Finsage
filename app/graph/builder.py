from langgraph.graph import END, START, StateGraph

from ..nodes import (
    InputGuardrailNode,
    calculator_node,
    fallback_node,
    generator_node,
    intent_classification,
    market_data_node,
    memory_load_node,
    memory_save_node,
    news_node,
    output_guardrails_node,
    planner_node,
    query_rewrite,
    risk_profiler_node,
    sentiment_node,
    verification_node,
)
from ..schemas import AgentState


def guardrail_route(state: AgentState) -> str:
    return "blocked" if state.get("blocked") else "safe"


def data_route(state: AgentState) -> str:
    """Where to go after query_rewriter + risk_profiler."""
    intent = state.get("intent")
    if intent == "multi_step":
        return "plan"          # decompose first, then fetch per step
    if intent == "live_data":
        return "market"
    if intent == "document":
        return "news"          # RAG skipped → at least pull news
    return "generate"          # conceptual → straight to LLM


def plan_route(state: AgentState) -> str:
    """After the planner: run a step, or finish if the plan is exhausted."""
    return "market" if state.get("plan_step") else "generate"


def after_data_route(state: AgentState) -> str:
    """After a data pass: next plan step, or generate the final answer."""
    if state.get("intent") == "multi_step" and not state.get("plan_exhausted"):
        return "plan"
    return "generate"


def verify_route(state: AgentState) -> str:
    v = state.get("verification") or {}
    attempts = state.get("attempts", 0)
    if v.get("ok") or attempts >= 2:
        return "ok"
    return "retry"


def build_graph():
    g = StateGraph(AgentState)

    # --- nodes ---
    g.add_node("memory_load", memory_load_node)
    g.add_node("input_guardrails", InputGuardrailNode)
    g.add_node("intent", intent_classification)
    g.add_node("query_rewriter", query_rewrite)
    g.add_node("risk_profiler", risk_profiler_node)

    g.add_node("planner", planner_node)
    g.add_node("market_data", market_data_node)
    g.add_node("news", news_node)
    g.add_node("sentiment", sentiment_node)
    g.add_node("calculator", calculator_node)

    g.add_node("generate", generator_node)
    g.add_node("verify", verification_node)
    g.add_node("fallback", fallback_node)
    g.add_node("output_guardrails", output_guardrails_node)
    g.add_node("memory_save", memory_save_node)

    # --- wiring ---
    g.add_edge(START, "memory_load")
    g.add_edge("memory_load", "input_guardrails")

    g.add_conditional_edges(
        "input_guardrails",
        guardrail_route,
        {"blocked": END, "safe": "intent"},
    )
    g.add_edge("intent", "query_rewriter")
    g.add_edge("query_rewriter", "risk_profiler")

    g.add_conditional_edges(
        "risk_profiler",
        data_route,
        {"market": "market_data", "news": "news",
         "plan": "planner", "generate": "generate"},
    )

    # multi_step: plan -> fetch -> plan -> fetch -> ... -> generate
    g.add_conditional_edges(
        "planner", plan_route,
        {"market": "market_data", "generate": "generate"},
    )

    g.add_edge("market_data", "news")
    g.add_edge("news", "sentiment")
    g.add_edge("sentiment", "calculator")
    g.add_conditional_edges(
        "calculator", after_data_route,
        {"plan": "planner", "generate": "generate"},
    )

    g.add_edge("generate", "verify")
    g.add_conditional_edges(
        "verify", verify_route, {"ok": "output_guardrails", "retry": "fallback"}
    )
    g.add_edge("fallback", "generate")
    g.add_edge("output_guardrails", "memory_save")
    g.add_edge("memory_save", END)

    return g.compile()


graph = build_graph() 

def render_graph_png(path: str = "Graph_dig.png") -> str:
    """Write a PNG of the compiled graph.

    Kept off the import path so importing `app.graph.builder` has no
    filesystem side effects (it used to rewrite the PNG on every import).
    """
    png_image = graph.get_graph().draw_mermaid_png()
    with open(path, "wb") as f:
        f.write(png_image)
    return path


    