from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def get_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Create and return a persistent SQLite checkpointer for short-term memory."""
    target_path = db_path if db_path is not None else str(config["memory"]["db_path"])
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)
    logger.info("Using SQLite checkpointer at %s", target_path)
    conn = sqlite3.connect(target_path, check_same_thread=False)
    return SqliteSaver(conn)
