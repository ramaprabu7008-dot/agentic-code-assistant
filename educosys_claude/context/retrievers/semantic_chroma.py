from __future__ import annotations

from functools import lru_cache
from typing import Any

import chromadb

from educosys_claude.context.indexers.semantic_chroma import get_chroma_collection
from educosys_claude.llm.factory import get_embedder
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_cached_embedder() -> Any:
    """Reuse the configured embedder across repeated retrieve() calls."""
    return get_embedder()


def retrieve(
    query: str,
    k: int = 5,
    *,
    collection: chromadb.Collection | None = None,
    embedder: Any = None,
) -> list[dict[str, Any]]:
    """Embed query and return the k most similar chunks from ChromaDB."""
    if not query.strip() or k <= 0:
        return []

    target_collection = collection if collection is not None else get_chroma_collection()
    total = target_collection.count()
    if total == 0:
        logger.warning("ChromaDB collection is empty; run index_codebase first")
        return []

    logger.info("Retrieving top %d chunks for query: %s", k, query)
    # Use the same embedder as the indexer - model must match or results will be wrong
    active_embedder = embedder if embedder is not None else _get_cached_embedder()
    query_embedding = active_embedder.embed_query(query)

    results = target_collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    chunks: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists, strict=False):
        info = meta or {}
        chunk_type = str(info.get("type", ""))
        name = str(info.get("name", ""))
        source = str(info.get("source", ""))

        chunks.append(
            {
                "content": doc or "",
                "source": source,
                "name": name,
                "type": chunk_type,
                "start_line": int(info.get("start_line", 0) or 0),
                "end_line": int(info.get("end_line", 0) or 0),
                "distance": float(dist),  # lower = more similar
            }
        )
        logger.debug("  Retrieved %s '%s' from %s (distance: %.4f)", chunk_type, name, source, dist)

    logger.info("Retrieved %d chunks", len(chunks))
    return chunks
