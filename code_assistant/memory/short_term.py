from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from code_assistant.config import config
from code_assistant.llm.factory import get_llm
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)


def get_checkpointer_db_path(db_path: str | None = None) -> str:
    """Resolve and prepare parent directory for the SQLite checkpointer database."""
    target_path = db_path if db_path is not None else str(config["memory"]["db_path"])
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)
    logger.info("Using SQLite checkpointer at %s", target_path)
    return target_path


def get_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Create and return a persistent SQLite checkpointer for short-term memory."""
    target_path = get_checkpointer_db_path(db_path)
    conn = sqlite3.connect(target_path, check_same_thread=False)
    return SqliteSaver(conn)


@asynccontextmanager
async def open_async_checkpointer(db_path: str | None = None) -> AsyncIterator[AsyncSqliteSaver]:
    """Open an async persistent SQLite checkpointer for async agent/MCP execution."""
    target_path = get_checkpointer_db_path(db_path)
    async with AsyncSqliteSaver.from_conn_string(target_path) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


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
