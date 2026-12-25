from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from educosys_claude.context.indexers.semantic_qdrant import (
    get_qdrant_client,
    get_qdrant_connection_params,
)
from educosys_claude.llm.factory import get_embedder
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_cached_embedder() -> Any:
    """Cache the embedding client across repeated retrieval calls."""
    return get_embedder()


def retrieve(
    query: str,
    k: int = 5,
    *,
    vector_store: QdrantVectorStore | None = None,
    embedder: Any = None,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return top-k semantically relevant code chunks for query from Qdrant."""
    if not query.strip() or k <= 0:
        return []

    active_embedder = embedder if embedder is not None else _get_cached_embedder()

    if vector_store is not None:
        active_store = vector_store
        active_client = vector_store.client
        target_collection = getattr(vector_store, "collection_name", None) or get_qdrant_connection_params()[2]
    else:
        url, api_key, default_collection = get_qdrant_connection_params()
        target_collection = collection_name or default_collection
        active_client = client if client is not None else get_qdrant_client(url=url, api_key=api_key)
        existing = {c.name for c in active_client.get_collections().collections}
        if target_collection not in existing:
            logger.warning("Qdrant collection '%s' does not exist; run index_codebase first", target_collection)
            return []
        active_store = QdrantVectorStore(
            client=active_client,
            collection_name=target_collection,
            embedding=active_embedder,
        )

    info = active_client.get_collection(target_collection)
    total = int(info.points_count or 0)
    if total == 0:
        logger.warning("Qdrant collection '%s' is empty; run index_codebase first", target_collection)
        return []

    logger.info("Retrieving top %d chunks from Qdrant for query: %s", k, query)
    results = active_store.similarity_search_with_score(query, k=min(k, total))

    chunks: list[dict[str, Any]] = []
    for doc, score in results:
        meta = doc.metadata or {}
        chunk_type = str(meta.get("type", ""))
        name = str(meta.get("name", ""))
        source = str(meta.get("source", ""))

        chunks.append(
            {
                "content": doc.page_content or "",
                "source": source,
                "name": name,
                "type": chunk_type,
                "start_line": int(meta.get("start_line", 0) or 0),
                "end_line": int(meta.get("end_line", 0) or 0),
                "score": float(score),
                "distance": float(1.0 - score),
            }
        )
        logger.debug("  Retrieved %s '%s' from %s (score: %.4f)", chunk_type, name, source, score)

    logger.info("Retrieved %d chunks from Qdrant", len(chunks))
    return chunks
