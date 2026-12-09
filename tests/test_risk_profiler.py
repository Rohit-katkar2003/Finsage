from app.nodes.risk_profiler_node import risk_profiler_node
from app.service import load_risk_profile, save_risk_profile


def test_defaults_when_nothing_set(base_state):
    base_state["risk_profile"] = {}
    profile = risk_profiler_node(base_state)["risk_profile"]
    assert profile["level"] == "moderate"
    assert profile["goal"] == "long-term growth"
    assert profile["horizon_years"] == 5


def test_request_overrides_defaults(base_state):
    base_state["risk_profile"] = {"level": "aggressive"}
    assert risk_profiler_node(base_state)["risk_profile"]["level"] == "aggressive"


def test_invalid_level_falls_back_to_moderate(base_state):
    base_state["risk_profile"] = {"level": "YOLO"}
    assert risk_profiler_node(base_state)["risk_profile"]["level"] == "moderate"


def test_persisted_profile_is_loaded(base_state):
    save_risk_profile("u-test", {"level": "conservative", "goal": "income", "horizon_years": 2})
    base_state["risk_profile"] = {}   # nothing supplied by the request
    profile = risk_profiler_node(base_state)["risk_profile"]
    assert profile["level"] == "conservative"
    assert profile["horizon_years"] == 2


def test_request_beats_persisted(base_state):
    save_risk_profile("u-test", {"level": "conservative", "goal": "income", "horizon_years": 2})
    base_state["risk_profile"] = {"level": "aggressive"}
    assert risk_profiler_node(base_state)["risk_profile"]["level"] == "aggressive"


def test_default_profile_does_not_clobber_a_real_choice(base_state):
    """Passing the framework default must not overwrite a stored preference."""
    save_risk_profile("u-test", {"level": "aggressive", "goal": "growth", "horizon_years": 10})
    base_state["risk_profile"] = {"level": "moderate", "goal": "long-term growth"}

    out = risk_profiler_node(base_state)

    assert out["risk_profile"]["level"] == "moderate"
    assert out["trace"][0]["persisted"] is False
    assert load_risk_profile("u-test")["level"] == "aggressive"


def test_profile_is_persisted_only_when_flagged(base_state):
    base_state["risk_profile"] = {"level": "aggressive", "goal": "growth"}
    base_state["risk_profile_set"] = True

    out = risk_profiler_node(base_state)

    assert out["trace"][0]["persisted"] is True
    assert load_risk_profile("u-test")["level"] == "aggressive"
