from __future__ import annotations

from typing import Any

from langchain.tools import tool

from educosys_claude.context.retrievers.factory import get_retriever
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def _format_chunk(chunk: dict[str, Any]) -> str:
    """Format a retrieved code chunk into readable LLM context."""
    return (
        f"File: {chunk['source']} (lines {chunk['start_line']}-{chunk['end_line']})\n"
        f"Type: {chunk['type']} - {chunk['name']}\n"
        f"Code:\n{chunk['content']}\n"
    )


@tool
def search_codebase(query: str) -> str:
    """Search the codebase for relevant classes, functions, or logic.
    Use this tool whenever you need to find code related to a question.
    """
    logger.info("Tool called: search_codebase with query: %s", query)
    chunks = get_retriever()(query, k=5)

    if not chunks:
        return "No relevant code found."

    return "\n---\n".join(_format_chunk(chunk) for chunk in chunks)
