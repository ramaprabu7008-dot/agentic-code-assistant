from __future__ import annotations

from collections.abc import Callable
from typing import Any

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def get_retriever() -> Callable[..., list[dict[str, Any]]]:
    """Return the right retrieve function based on vector_store in config."""
    vs_cfg = config.get("vector_store", {})
    vector_store = str(vs_cfg.get("provider", "chromadb")).strip().lower()
    retrieval_mode = str(vs_cfg.get("retrieval_mode", "hybrid")).strip().lower()
    logger.info("Using vector store retriever: %s (mode=%s)", vector_store, retrieval_mode)

    if vector_store == "qdrant":
        if retrieval_mode in ("hybrid", "sparse"):
            from .hybrid_qdrant import retrieve

            return retrieve
        if retrieval_mode == "dense":
            from .semantic_qdrant import retrieve

            return retrieve
        raise ValueError(f"Unsupported Qdrant retrieval_mode: {retrieval_mode}")

    if vector_store == "chromadb":
        from .semantic_chroma import retrieve

        return retrieve
    raise ValueError(f"Unsupported vector store provider: {vector_store}")
