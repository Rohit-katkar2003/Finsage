from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB = Path("memory.db")

_RISK_FIELDS = ("level", "goal", "horizon_years")


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB, check_same_thread=False)
    c.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            session_id TEXT, user_id TEXT, query TEXT, answer TEXT,
            intent TEXT, tickers TEXT, ts REAL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            session_id TEXT, query TEXT, rating INTEGER, ts REAL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS risk_profiles (
            user_id TEXT PRIMARY KEY, level TEXT, goal TEXT,
            horizon_years INTEGER, updated_at REAL
        )
    """)
    c.commit()
    return c


def load_history(session_id: str, limit: int = 5) -> list[dict]:
    c = _conn()
    rows = c.execute(
        "SELECT query, answer FROM turns WHERE session_id=? ORDER BY ts DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    c.close()
    return [{"query": q, "answer": a} for q, a in reversed(rows)]


def save_turn(session_id: str, user_id: str, query: str, answer: str,
              intent: str, tickers: list[str]) -> None:
    c = _conn()
    c.execute(
        "INSERT INTO turns VALUES (?,?,?,?,?,?,?)",
        (session_id, user_id, query, answer, intent, json.dumps(tickers), time.time()),
    )
    c.commit()
    c.close()


def record_feedback(session_id: str, query: str, rating: int) -> None:
    """Store a user rating for a turn so it can feed future tuning."""
    c = _conn()
    c.execute(
        "INSERT INTO feedback VALUES (?,?,?,?)",
        (session_id, query, int(rating), time.time()),
    )
    c.commit()
    c.close()


def load_risk_profile(user_id: str) -> dict | None:
    """A user's saved risk profile, or None if they never set one."""
    if not user_id:
        return None
    c = _conn()
    row = c.execute(
        "SELECT level, goal, horizon_years FROM risk_profiles WHERE user_id=?",
        (user_id,),
    ).fetchone()
    c.close()
    if not row:
        return None
    return {
        "level": row[0],
        "goal": row[1],
        "horizon_years": row[2],
    }


def save_risk_profile(user_id: str, profile: dict) -> None:
    """Persist a user's risk profile (upsert on user_id)."""
    if not user_id:
        return
    c = _conn()
    c.execute("""
        INSERT INTO risk_profiles (user_id, level, goal, horizon_years, updated_at)
        VALUES (?,?,?,?,?)
        ON CONFLICT(user_id) DO UPDATE SET
            level=EXCLUDED.level,
            goal=EXCLUDED.goal,
            horizon_years=EXCLUDED.horizon_years,
            updated_at=EXCLUDED.updated_at
    """, (
        user_id,
        profile.get("level"),
        profile.get("goal"),
        profile.get("horizon_years"),
        time.time(),
    ))
    c.commit()
    c.close()
