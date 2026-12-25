from __future__ import annotations

from collections.abc import Callable
from typing import Any

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def _get_vector_store_settings() -> tuple[str, str]:
    """Return normalized (provider, retrieval_mode) settings from config.yaml."""
    vs_cfg = config.get("vector_store", {})
    provider = str(vs_cfg.get("provider", "chromadb")).strip().lower()
    retrieval_mode = str(vs_cfg.get("retrieval_mode", "hybrid")).strip().lower()
    return provider, retrieval_mode


def get_indexer() -> Callable[..., Any]:
    """Return the right index_codebase function based on vector_store in config."""
    vector_store, retrieval_mode = _get_vector_store_settings()
    logger.info("Using vector store indexer: %s (mode=%s)", vector_store, retrieval_mode)

    if vector_store == "qdrant":
        if retrieval_mode in ("hybrid", "sparse"):
            from .hybrid_qdrant import index_codebase

            return index_codebase
        if retrieval_mode == "dense":
            from .semantic_qdrant import index_codebase

            return index_codebase
        raise ValueError(f"Unsupported Qdrant retrieval_mode: {retrieval_mode}")

    if vector_store == "chromadb":
        from .semantic_chroma import index_codebase

        return index_codebase
    raise ValueError(f"Unsupported vector store provider: {vector_store}")


def get_index_inspector() -> Callable[[Any], None]:
    """Return the right show_index function based on vector_store in config."""
    vector_store, retrieval_mode = _get_vector_store_settings()
    logger.info("Using vector store index inspector: %s (mode=%s)", vector_store, retrieval_mode)

    if vector_store == "qdrant":
        if retrieval_mode in ("hybrid", "sparse"):
            from .hybrid_qdrant import show_index

            return show_index
        if retrieval_mode == "dense":
            from .semantic_qdrant import show_index

            return show_index
        raise ValueError(f"Unsupported Qdrant retrieval_mode: {retrieval_mode}")

    if vector_store == "chromadb":
        from .semantic_chroma import show_index

        return show_index
    raise ValueError(f"Unsupported vector store provider: {vector_store}")
