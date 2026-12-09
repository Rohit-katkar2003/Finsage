from __future__ import annotations

import contextlib
import re
import time

from ..schemas import AgentState
from ..utils.text import has_citation

# Numbers as they appear inside tool output.
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# Numbers as they appear in prose, with an optional percent / scale suffix.
ANSWER_NUM_RE = re.compile(
    r"[-+]?[\d,]*\d(?:\.\d+)?(?P<suffix>[%]|[TBMK])?",
    re.IGNORECASE,
)

# Years are almost never grounded claims.
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

_SUFFIX_SCALE = {"T": 1e12, "B": 1e9, "M": 1e6, "K": 1e3}

# How close is close enough -- e.g. 20.05 cited as "20".
_REL_TOL = 0.05


def _parse_token(match: re.Match) -> list[float]:
    """Candidate values for a prose number.

    A percentage yields both the fraction and the raw percent, because tool
    output uses decimals (0.15) while prose usually says "15%".
    """
    text = match.group(0).replace(",", "")
    suffix = match.group("suffix")
    value = float(text[:-1] if suffix else text)
    if suffix == "%":
        return [value / 100.0, value]
    if suffix:
        return [value * _SUFFIX_SCALE[suffix.upper()]]
    return [value]


def _collect_ground(state: AgentState) -> tuple[set[str], list[float]]:
    """Every number in the tool outputs, as raw strings and as floats."""
    raw: set[str] = set()
    values: list[float] = []
    for blob in (
        state.get("market_data") or {},
        state.get("metrics") or {},
        state.get("sentiment") or {},
        state.get("news") or [],
    ):
        for token in NUM_RE.findall(str(blob)):
            raw.add(token)
            with contextlib.suppress(ValueError):
                values.append(float(token))
    return raw, values


def _grounded(token: str, candidates: list[float],
              raw: set[str], values: list[float]) -> bool:
    if token in raw:
        return True
    for candidate in candidates:
        for ground in values:
            span = max(abs(candidate), abs(ground))
            if abs(candidate - ground) <= max(span * _REL_TOL, 1e-9):
                return True
    return False


def verification_node(state: AgentState):
    answer = state.get("answer", "") or ""
    raw, values = _collect_ground(state)

    unsupported = []
    for match in ANSWER_NUM_RE.finditer(answer):
        suffix = match.group("suffix")
        token = match.group(0).lstrip("+-")
        numeric_part = token[:-1] if suffix else token
        try:
            plain = float(numeric_part.replace(",", ""))
        except ValueError:
            continue

        # Ordinals, list markers and years are not grounded claims. The
        # small-integer skip only applies without a suffix: "2%" is a claim.
        if YEAR_RE.match(numeric_part) or (not suffix and plain.is_integer() and abs(plain) < 10):
            continue

        if not _grounded(token, _parse_token(match), raw, values):
            unsupported.append(match.group(0))

    factual_intent = state.get("intent") in ("live_data", "multi_step", "document")
    ok = not unsupported and (has_citation(answer) or not factual_intent)

    notes = ""
    if unsupported:
        notes = f"Unsupported numbers: {unsupported[:8]}"
    elif factual_intent and not has_citation(answer):
        notes = "No citations provided for a factual answer."

    return {
        "verification": {"ok": ok, "unsupported": unsupported, "notes": notes},
        "trace": [{"node": "verify", "ok": ok,
                   "unsupported": len(unsupported),
                   "t": round(time.time(), 3)}],
    }
