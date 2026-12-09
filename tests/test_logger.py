import logging
from pathlib import Path

from app.utils.logger import configure_logging


def test_configure_logging_is_idempotent(caplog, tmp_path):
    """Calling it twice (e.g. uvicorn --reload) must not double every line."""
    log_file = tmp_path / "app.jsonl"
    first = configure_logging(log_file=log_file)
    second = configure_logging(log_file=log_file)

    assert first is second
    # Only our own file handler, counted by path so pytest's capture handler
    # is not mistaken for a duplicate.
    ours = [
        h for h in logging.getLogger().handlers
        if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file
    ]
    assert len(ours) == 1


def test_configured_logging_reaches_a_file(caplog, tmp_path):
    log_file = tmp_path / "app.jsonl"
    logger = configure_logging(log_file=log_file)

    logger.critical("boom")

    assert "boom" in caplog.text
    assert log_file.exists()
    assert "boom" in log_file.read_text(encoding="utf-8")


def test_configure_logging_keeps_host_handlers(tmp_path):
    """A host application's handlers must survive reconfiguration."""
    root = logging.getLogger()
    host = logging.StreamHandler()
    host.name = "host-marker"
    root.addHandler(host)
    try:
        configure_logging(log_file=tmp_path / "app.jsonl")
        assert host in root.handlers
    finally:
        root.removeHandler(host)
