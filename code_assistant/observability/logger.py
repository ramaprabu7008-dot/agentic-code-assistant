from __future__ import annotations

import logging
import os

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_PACKAGE_LOGGER_NAME = "code_assistant"

# Suppress noisy third-party HTTP/SDK logs by default.
logging.basicConfig(level=logging.WARNING, format=_LOG_FORMAT)


def _resolve_log_level(level_name: str | None) -> int:
    candidate = (level_name or os.getenv("CODE_ASSISTANT_LOG_LEVEL", "WARNING")).strip().upper()
    resolved = logging.getLevelName(candidate)
    return resolved if isinstance(resolved, int) else logging.WARNING


def configure_logging(verbose: bool = False, level: str | None = None) -> None:
    """Configure the code_assistant package logger level without touching root handlers."""
    target_level = logging.DEBUG if verbose else _resolve_log_level(level)
    logging.getLogger(_PACKAGE_LOGGER_NAME).setLevel(target_level)


configure_logging()


def get_logger(name: str) -> logging.Logger:
    """Return a module logger inheriting the package-level configuration."""
    return logging.getLogger(name)
