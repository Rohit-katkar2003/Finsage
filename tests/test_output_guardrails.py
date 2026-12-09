from app.nodes.output_guardrails import DISCLAIMER, output_guardrails_node


def test_adds_disclaimer(base_state):
    base_state["answer"] = "Something."
    out = output_guardrails_node(base_state)
    assert DISCLAIMER in out["answer"]


def test_does_not_duplicate_disclaimer(base_state):
    base_state["answer"] = f"Something.\n\n{DISCLAIMER}"
    out = output_guardrails_node(base_state)
    assert out["answer"].count(DISCLAIMER) == 1


def test_citations_and_confidence(base_state):
    base_state["answer"] = "See [yfinance:AAPL]."
    base_state["tickers"] = ["AAPL"]
    base_state["news"] = [{"publisher": "Reuters"}]
    base_state["verification"] = {"ok": True, "unsupported": []}
    base_state["intent"] = "live_data"
    out = output_guardrails_node(base_state)
    assert "yfinance:AAPL" in out["citations"]
    assert "news:Reuters" in out["citations"]
    assert out["confidence"] >= 0.9


def test_low_confidence_when_no_market_data(base_state):
    base_state["answer"] = "x"
    base_state["intent"] = "live_data"
    base_state["verification"] = {"ok": True}
    out = output_guardrails_node(base_state)
    assert out["confidence"] <= 0.4


def test_verified_without_citation_is_medium(base_state):
    """Plausible but unattributed -> medium, not high."""
    base_state["answer"] = "It looks stable."
    base_state["intent"] = "conceptual"
    base_state["verification"] = {"ok": True, "unsupported": []}
    assert output_guardrails_node(base_state)["confidence"] == 0.7


def test_failed_verification_is_low(base_state):
    """A rejected answer stays low even though it happens to be cited."""
    base_state["answer"] = "It is up 12% [yfinance:AAPL]."
    base_state["intent"] = "conceptual"
    base_state["verification"] = {"ok": False, "unsupported": ["12"]}
    assert output_guardrails_node(base_state)["confidence"] == 0.6


def test_no_data_penalty_only_applies_to_data_intents(base_state):
    """A conceptual answer needs no market data, so it is not penalised."""
    base_state["answer"] = "A P/E ratio compares price to earnings [wiki:investopedia]."
    base_state["intent"] = "conceptual"
    base_state["verification"] = {"ok": True, "unsupported": []}
    assert output_guardrails_node(base_state)["confidence"] >= 0.9