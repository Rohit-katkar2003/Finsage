from app.service import memory


def test_save_and_load(isolated_sqlite):
    memory.save_turn("s1", "u1", "q1", "a1", "conceptual", [])
    memory.save_turn("s1", "u1", "q2", "a2", "live_data", ["AAPL"])
    hist = memory.load_history("s1", limit=5)
    assert len(hist) == 2
    assert hist[0]["query"] == "q1"
    assert hist[1]["query"] == "q2"


def test_load_empty(isolated_sqlite):
    assert memory.load_history("nope") == []


def test_risk_profile_roundtrip(isolated_sqlite):
    assert memory.load_risk_profile("u1") is None
    memory.save_risk_profile("u1", {"level": "aggressive", "goal": "growth", "horizon_years": 3})
    assert memory.load_risk_profile("u1") == {
        "level": "aggressive", "goal": "growth", "horizon_years": 3,
    }


def test_risk_profile_upserts_by_user(isolated_sqlite):
    memory.save_risk_profile("u1", {"level": "conservative", "goal": "income", "horizon_years": 2})
    memory.save_risk_profile("u1", {"level": "moderate", "goal": "growth", "horizon_years": 5})
    profile = memory.load_risk_profile("u1")
    assert profile["level"] == "moderate"
    assert profile["horizon_years"] == 5
    c = memory._conn()
    count = c.execute("SELECT COUNT(*) FROM risk_profiles WHERE user_id='u1'").fetchone()[0]
    c.close()
    assert count == 1


def test_record_feedback(isolated_sqlite):
    memory.record_feedback("s1", "q", 4)
    c = memory._conn()
    rows = c.execute("SELECT session_id, query, rating FROM feedback").fetchall()
    c.close()
    assert rows == [("s1", "q", 4)]


def test_memory_save_records_feedback(base_state, isolated_sqlite):
    """A user rating on the turn is captured, not dropped."""
    from app.nodes import memory_save_node

    base_state["query"] = "Is Apple a good buy?"
    base_state["answer"] = "Depends."
    base_state["intent"] = "live_data"
    base_state["tickers"] = ["AAPL"]
    base_state["feedback_rating"] = 5

    assert memory_save_node(base_state)["trace"][0]["ok"] is True

    c = memory._conn()
    turns = c.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
    feedback = c.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    c.close()
    assert turns == 1
    assert feedback == 1


def test_memory_save_without_rating_stores_no_feedback(base_state, isolated_sqlite):
    from app.nodes import memory_save_node

    base_state["query"] = "q"
    base_state["answer"] = "a"
    memory_save_node(base_state)

    c = memory._conn()
    assert c.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0
    c.close()
