from __future__ import annotations

from collections.abc import Callable
from typing import Any

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def _get_vector_store_provider() -> str:
    """Return the normalized vector store provider configured in config.yaml."""
    return str(config.get("vector_store", {}).get("provider", "chromadb")).strip().lower()


def get_indexer() -> Callable[..., Any]:
    """Return the right index_codebase function based on vector_store in config."""
    vector_store = _get_vector_store_provider()
    logger.info("Using vector store indexer: %s", vector_store)

    if vector_store == "qdrant":
        from .semantic_qdrant import index_codebase

        return index_codebase
    if vector_store == "chromadb":
        from .semantic_chroma import index_codebase

        return index_codebase
    raise ValueError(f"Unsupported vector store provider: {vector_store}")


def get_index_inspector() -> Callable[[Any], None]:
    """Return the right show_index function based on vector_store in config."""
    vector_store = _get_vector_store_provider()
    logger.info("Using vector store index inspector: %s", vector_store)

    if vector_store == "qdrant":
        from .semantic_qdrant import show_index

        return show_index
    if vector_store == "chromadb":
        from .semantic_chroma import show_index

        return show_index
    raise ValueError(f"Unsupported vector store provider: {vector_store}")
