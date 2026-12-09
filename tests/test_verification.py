from app.nodes.verification_node import verification_node


def test_all_numbers_supported(base_state):
    base_state["answer"] = "The P/E is 20.0 [yfinance:AAPL]."
    base_state["metrics"] = {"AAPL": {"pe_ratio": 20.0}}
    base_state["intent"] = "live_data"
    out = verification_node(base_state)
    assert out["verification"]["ok"] is True


def test_unsupported_number_detected(base_state):
    base_state["answer"] = "The P/E is 99.9 [yfinance:AAPL]."
    base_state["metrics"] = {"AAPL": {"pe_ratio": 20.0}}
    base_state["intent"] = "live_data"
    out = verification_node(base_state)
    assert out["verification"]["ok"] is False
    assert "99.9" in out["verification"]["unsupported"]


def test_missing_citation_fails_factual(base_state):
    base_state["answer"] = "The P/E is 20.0."
    base_state["metrics"] = {"AAPL": {"pe_ratio": 20.0}}
    base_state["intent"] = "live_data"
    out = verification_node(base_state)
    assert out["verification"]["ok"] is False


def test_conceptual_no_citation_ok(base_state):
    base_state["answer"] = "The P/E ratio compares price to earnings."
    base_state["intent"] = "conceptual"
    assert verification_node(base_state)["verification"]["ok"] is True


def test_percent_matches_decimal_in_data(base_state):
    """Prose "15%" should ground against tool output stored as 0.15."""
    base_state["answer"] = "Profit margin is 15% [yfinance:AAPL]."
    base_state["metrics"] = {"AAPL": {"profit_margin": 0.15}}
    base_state["intent"] = "live_data"
    assert verification_node(base_state)["verification"]["ok"] is True


def test_scaled_number_matches_market_cap(base_state):
    base_state["answer"] = "Market cap is $1.0B [yfinance:AAPL]."
    base_state["market_data"] = {"AAPL": {"market_cap": 1_000_000_000}}
    base_state["intent"] = "live_data"
    assert verification_node(base_state)["verification"]["ok"] is True


def test_unscaled_small_percent_is_still_checked(base_state):
    """A fabricated 2% must not slip through the ordinal skip."""
    base_state["answer"] = "Margin is 2% [yfinance:AAPL]."
    base_state["metrics"] = {"AAPL": {"profit_margin": 0.15}}
    base_state["intent"] = "live_data"
    out = verification_node(base_state)
    assert out["verification"]["ok"] is False
    assert "2%" in out["verification"]["unsupported"]


def test_years_are_not_treated_as_claims(base_state):
    base_state["answer"] = "In 2024 earnings rose [yfinance:AAPL]."
    base_state["metrics"] = {"AAPL": {}}
    base_state["intent"] = "live_data"
    assert verification_node(base_state)["verification"]["ok"] is True


def test_rounding_within_tolerance_is_grounded(base_state):
    base_state["answer"] = "The P/E is 20 [yfinance:AAPL]."
    base_state["metrics"] = {"AAPL": {"pe_ratio": 20.05}}
    base_state["intent"] = "live_data"
    assert verification_node(base_state)["verification"]["ok"] is True


def test_footnote_brackets_are_not_citations(base_state):
    base_state["answer"] = "The P/E is 20.0 [1]."
    base_state["metrics"] = {"AAPL": {"pe_ratio": 20.0}}
    base_state["intent"] = "live_data"
    assert verification_node(base_state)["verification"]["ok"] is False