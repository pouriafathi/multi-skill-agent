"""Logging setup: a rotating file log for debugging plus an optional console handler."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.logging import RichHandler

PACKAGE_LOGGER = "skill_agent"
_NOISY_LIBRARIES = ("httpx", "httpcore", "openai", "langsmith", "urllib3")
_FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"


def configure_logging(
    level: str = "INFO", log_file: Path | None = None, *, console: bool = False
) -> None:
    """Configure the package logger.

    Args:
        level: minimum level written to the log file.
        log_file: where to write logs; parent folders are created. None disables it.
        console: also print DEBUG+ logs to the terminal (the CLI's --verbose flag).
    """
    logger = logging.getLogger(PACKAGE_LOGGER)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(level.upper())
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        logger.addHandler(file_handler)

    if console:
        console_handler = RichHandler(show_path=False, markup=False, rich_tracebacks=True)
        console_handler.setLevel(logging.DEBUG)
        logger.addHandler(console_handler)

    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    # HTTP client libraries log every request at INFO; keep them quiet.
    for name in _NOISY_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)
