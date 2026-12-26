from __future__ import annotations

import uuid
from pathlib import Path

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def _session_file(session_file: Path | None = None) -> Path:
    """Return the path storing the active session ID."""
    if session_file is not None:
        return session_file
    return Path(config["memory"]["db_path"]).parent / "current_session"


def get_current_session(*, session_file: Path | None = None) -> str:
    """Return the persisted session ID, or create a new session if none exists."""
    target = _session_file(session_file)
    if target.is_file():
        session_id = target.read_text(encoding="utf-8").strip()
        if session_id:
            logger.info("Resuming session: %s", session_id)
            return session_id
    return new_session(session_file=target)


def new_session(*, session_file: Path | None = None) -> str:
    """Generate a new UUID session ID, persist it, and return it."""
    session_id = str(uuid.uuid4())
    target = _session_file(session_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(session_id, encoding="utf-8")
    logger.info("Started new session: %s", session_id)
    return session_id


def switch_session(session_id: str, *, session_file: Path | None = None) -> str:
    """Switch the active persisted session to session_id."""
    cleaned = session_id.strip()
    if not cleaned:
        raise ValueError("Session ID cannot be empty.")

    target = _session_file(session_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(cleaned, encoding="utf-8")
    logger.info("Switched to session: %s", cleaned)
    return cleaned
