from __future__ import annotations

import inspect
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk

from educosys_claude.agent.factory import build_agent
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_default_agent() -> Any:
    """Build and cache the default compiled LangChain agent graph."""
    return build_agent()


def _extract_text(content: Any) -> str:
    """Normalize string or block-list AIMessage content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "\n".join(part for part in parts if part)
    return str(content)


def _accepts_config(method: Any) -> bool:
    """Check whether invoke/stream accepts a config keyword argument."""
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "config" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def handle_query(question: str, thread_id: str = "default", *, agent: Any = None) -> str:
    """Entry point for user queries - runs the compiled agent and returns its answer."""
    cleaned = question.strip()
    if not cleaned:
        return "Please enter a valid question."

    logger.info("Handling query: %s (thread=%s)", cleaned, thread_id)
    active_agent = agent if agent is not None else _get_default_agent()
    payload = {"messages": [{"role": "user", "content": cleaned}]}

    if _accepts_config(active_agent.invoke):
        response = active_agent.invoke(payload, config={"configurable": {"thread_id": thread_id}})
    else:
        response = active_agent.invoke(payload)
    return _extract_text(response["messages"][-1].content)


def stream_query(question: str, thread_id: str = "default", *, agent: Any = None) -> Iterator[str]:
    """Stream text tokens from the compiled agent, falling back to single-shot invoke."""
    cleaned = question.strip()
    if not cleaned:
        yield "Please enter a valid question."
        return

    logger.info("Streaming query: %s (thread=%s)", cleaned, thread_id)
    active_agent = agent if agent is not None else _get_default_agent()

    if not hasattr(active_agent, "stream"):
        yield handle_query(cleaned, thread_id=thread_id, agent=active_agent)
        return

    payload = {"messages": [{"role": "user", "content": cleaned}]}
    kwargs: dict[str, Any] = {"stream_mode": "messages"}
    if _accepts_config(active_agent.stream):
        kwargs["config"] = {"configurable": {"thread_id": thread_id}}

    for item in active_agent.stream(payload, **kwargs):
        message = item[0] if isinstance(item, tuple) and item else item
        if not isinstance(message, (AIMessage, AIMessageChunk)):
            continue
        text = _extract_text(message.content)
        if text:
            yield text
