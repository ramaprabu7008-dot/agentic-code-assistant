from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver

from educosys_claude.config import config
from educosys_claude.llm.factory import get_llm
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def get_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Create and return a persistent SQLite checkpointer for short-term memory."""
    target_path = db_path if db_path is not None else str(config["memory"]["db_path"])
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)
    logger.info("Using SQLite checkpointer at %s", target_path)
    conn = sqlite3.connect(target_path, check_same_thread=False)
    return SqliteSaver(conn)


def get_session_history(thread_id: str, *, db_path: str | None = None) -> list[dict[str, Any]]:
    """Return user/assistant conversation history persisted in SQLite for thread_id."""
    checkpointer = get_checkpointer(db_path)
    try:
        config_ = {"configurable": {"thread_id": thread_id}}
        checkpoint = checkpointer.get(config_)
        if not checkpoint:
            return []
        messages = checkpoint.get("channel_values", {}).get("messages", [])
        return [
            {
                "role": "user" if getattr(m, "type", "") == "human" else "assistant",
                "content": m.content,
            }
            for m in messages
        ]
    finally:
        checkpointer.conn.close()


def get_summarization_middleware(
    llm: Any = None,
    *,
    trigger_tokens: int | None = None,
    keep_messages: int | None = None,
) -> SummarizationMiddleware:
    """Build middleware that summarizes older conversation turns past token budget."""
    active_model = llm if llm is not None else get_llm()
    memory_cfg = config.get("memory", {})
    tokens_limit = (
        trigger_tokens if trigger_tokens is not None else int(memory_cfg.get("summarize_at_tokens", 4000))
    )
    messages_keep = (
        keep_messages if keep_messages is not None else int(memory_cfg.get("keep_last_messages", 20))
    )
    return SummarizationMiddleware(
        model=active_model,
        trigger=("tokens", tokens_limit),
        keep=("messages", messages_keep),
    )
