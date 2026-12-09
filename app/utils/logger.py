"""Logging setup for Finsage.

Configure the *root* logger once at process start (see `configure_logging`).
Every app module uses `logging.getLogger(__name__)`, so configuring root is
what makes them actually emit — without it the records are dropped.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_NAME = "financial_ai_agent"

FORMATTER = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

# Handlers added by this module. Only these are removed on reconfigure, so a
# host application's own handlers (pytest's caplog included) are left alone.
_MANAGED: list[logging.Handler] = []


def configure_logging(level: int | str = logging.INFO,
                      log_file: str | Path | None = None) -> logging.Logger:
    """Set up root logging once; returns the app logger.

    Idempotent — safe to call from every entrypoint and on reloads.
    """
    root = logging.getLogger()
    root.setLevel(level)

    for handler in _MANAGED:
        root.removeHandler(handler)
    _MANAGED.clear()

    formatter = logging.Formatter(FORMATTER)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    root.addHandler(console)
    _MANAGED.append(console)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
        _MANAGED.append(file_handler)

    # Third-party noise we never need.
    for noisy in ("httpx", "httpcore", "urllib3", "yfinance"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger(_NAME)


logger = configure_logging()
