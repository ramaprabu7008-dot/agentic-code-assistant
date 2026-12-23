from __future__ import annotations

from functools import lru_cache
from typing import Any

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


def handle_query(question: str, *, agent: Any = None) -> str:
    """Entry point for user queries - runs the compiled agent and returns its answer."""
    cleaned = question.strip()
    if not cleaned:
        return "Please enter a valid question."

    logger.info("Handling query: %s", cleaned)
    active_agent = agent if agent is not None else _get_default_agent()
    response = active_agent.invoke({"messages": [{"role": "user", "content": cleaned}]})
    return _extract_text(response["messages"][-1].content)
