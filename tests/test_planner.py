"""Tests for the plan-then-execute loop.

`importlib` is needed to reach these modules: `app.nodes.__init__` re-exports
functions whose names shadow the modules that define them.
"""

import importlib
import json

import pytest

planner = importlib.import_module("app.nodes.planner_node")

TWO_STEPS = (
    '{"steps": [{"goal": "MSFT valuation", "tickers": ["MSFT"]},'
    ' {"goal": "GOOGL valuation", "tickers": ["GOOGL"]}]}'
)


def _patch(raw):
    planner.CLIENT.generate = lambda *a, **k: raw


@pytest.fixture
def multi_step_state(base_state):
    base_state["intent"] = "multi_step"
    base_state["rewritten_query"] = "Compare Microsoft and Google on valuation"
    base_state["tickers"] = []
    return base_state


class TestPlanning:
    def test_builds_plan_and_yields_first_step(self, multi_step_state):
        _patch(TWO_STEPS)
        out = planner.planner_node(multi_step_state)
        assert [s["goal"] for s in out["plan"]] == ["MSFT valuation", "GOOGL valuation"]
        assert out["plan_step"]["tickers"] == ["MSFT"]
        assert out["plan_index"] == 1
        assert out["plan_exhausted"] is False
        assert out["step_query"] == "MSFT valuation"
        assert out["tickers"] == ["MSFT"]

    def test_advances_through_steps(self, multi_step_state):
        _patch(TWO_STEPS)
        first = planner.planner_node(multi_step_state)
        second = planner.planner_node({**multi_step_state, **first})
        assert second["plan_step"]["tickers"] == ["GOOGL"]
        assert second["plan_index"] == 2

    def test_exhausts_and_stops(self, multi_step_state):
        _patch(TWO_STEPS)
        state = multi_step_state
        for _ in range(2):
            state = {**state, **planner.planner_node(state)}
        out = planner.planner_node(state)
        assert out["plan_step"] is None
        assert out["plan_exhausted"] is True
        # index must not keep climbing once the plan is done
        assert out["plan_index"] == 2


class TestDegradation:
    def test_planner_failure_yields_empty_plan(self, multi_step_state):
        planner.CLIENT.generate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("500"))
        out = planner.planner_node(multi_step_state)
        assert out["plan"] == []
        assert out["plan_step"] is None
        assert out["plan_exhausted"] is True

    def test_unparseable_plan_is_dropped(self, multi_step_state):
        _patch("definitely not json")
        out = planner.planner_node(multi_step_state)
        assert out["plan"] == []
        assert out["plan_exhausted"] is True

    def test_empty_or_goalless_steps_are_dropped(self, multi_step_state):
        _patch('{"steps": [{"goal": "", "tickers": ["AAPL"]}, {"goal": "  "}]}')
        assert planner.planner_node(multi_step_state)["plan"] == []

    def test_step_tickers_are_uppercased_and_capped(self, multi_step_state):
        _patch('{"steps": [{"goal": "x", "tickers": ["msft", "googl", "aapl", "amzn"]}, {"goal": "y"}]}')
        out = planner.planner_node(multi_step_state)
        assert out["plan"][0]["tickers"] == ["MSFT", "GOOGL", "AAPL"]

    def test_non_multi_step_never_calls_the_llm(self, base_state):
        base_state["intent"] = "conceptual"
        called = []
        planner.CLIENT.generate = lambda *a, **k: called.append(1) or "{}"
        out = planner.planner_node(base_state)
        assert called == []
        assert out["plan_exhausted"] is True


class TestMaxSteps:
    def test_plan_is_capped(self, multi_step_state):
        steps = [{"goal": f"s{i}", "tickers": []} for i in range(10)]
        _patch(json.dumps({"steps": steps}))
        out = planner.planner_node(multi_step_state)
        assert len(out["plan"]) == planner.MAX_STEPS
