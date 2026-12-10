"""Unit tests for logging configuration."""

import logging

from skill_agent.logging_config import PACKAGE_LOGGER, configure_logging


def test_file_logging_writes_package_messages(tmp_path):
    log_file = tmp_path / "logs" / "agent.log"

    configure_logging("INFO", log_file)
    logging.getLogger(f"{PACKAGE_LOGGER}.test").info("hello from the test")
    for handler in logging.getLogger(PACKAGE_LOGGER).handlers:
        handler.flush()

    assert "hello from the test" in log_file.read_text(encoding="utf-8")
    configure_logging(log_file=None)  # detach the file handler again


def test_reconfiguring_does_not_duplicate_handlers(tmp_path):
    configure_logging(log_file=tmp_path / "a.log", console=True)
    configure_logging(log_file=tmp_path / "a.log", console=True)

    assert len(logging.getLogger(PACKAGE_LOGGER).handlers) == 2
    configure_logging(log_file=None)


def test_noisy_http_libraries_are_quiet():
    configure_logging(log_file=None)

    assert logging.getLogger("httpx").level == logging.WARNING
