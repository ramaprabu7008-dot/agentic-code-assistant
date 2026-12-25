from __future__ import annotations

from collections.abc import Callable
from typing import Any

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def get_retriever() -> Callable[..., list[dict[str, Any]]]:
    """Return the right retrieve function based on vector_store in config."""
    vector_store = str(config.get("vector_store", {}).get("provider", "chromadb")).strip().lower()
    logger.info("Using vector store retriever: %s", vector_store)

    if vector_store == "qdrant":
        from .semantic_qdrant import retrieve

        return retrieve
    if vector_store == "chromadb":
        from .semantic_chroma import retrieve

        return retrieve
    raise ValueError(f"Unsupported vector store provider: {vector_store}")
