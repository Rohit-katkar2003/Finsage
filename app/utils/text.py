"""Shared text helpers for the guard / verify stages."""

from __future__ import annotations

import re

# A citation is a bracketed token carrying a scheme: [yfinance:AAPL],
# [news:Reuters]. Requiring the colon keeps real citations passing while
# rejecting footnote markers like [1] or incidental brackets.
CITATION_RE = re.compile(r"\[[^\]\n]{0,40}:[^\]\n]{1,80}\]")


def has_citation(answer: str | None) -> bool:
    return bool(CITATION_RE.search(answer or ""))
