from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from educosys_claude.context.indexers.hybrid_qdrant import (
    _collection_matches_mode,
    get_retrieval_mode,
    get_sparse_embedder,
)
from educosys_claude.context.indexers.semantic_qdrant import (
    get_qdrant_client,
    get_qdrant_connection_params,
)
from educosys_claude.llm.factory import get_embedder
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_cached_embedder() -> Any:
    """Cache the dense embedding client across repeated retrieval calls."""
    return get_embedder()


def retrieve(
    query: str,
    k: int = 5,
    *,
    vector_store: QdrantVectorStore | None = None,
    embedder: Any = None,
    sparse_embedder: Any = None,
    retrieval_mode: RetrievalMode | None = None,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return top-k chunks using Qdrant dense, sparse BM25, or RRF hybrid retrieval."""
    if not query.strip() or k <= 0:
        return []

    active_mode = retrieval_mode if retrieval_mode is not None else get_retrieval_mode()

    if vector_store is not None:
        active_store = vector_store
        active_client = vector_store.client
        target_collection = getattr(vector_store, "collection_name", None) or get_qdrant_connection_params()[2]
    else:
        active_embedder = (
            embedder
            if embedder is not None
            else (_get_cached_embedder() if active_mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID) else None)
        )
        active_sparse = (
            sparse_embedder
            if sparse_embedder is not None
            else (get_sparse_embedder() if active_mode in (RetrievalMode.SPARSE, RetrievalMode.HYBRID) else None)
        )

        url, api_key, default_collection = get_qdrant_connection_params()
        target_collection = collection_name or default_collection
        active_client = client if client is not None else get_qdrant_client(url=url, api_key=api_key)
        existing = {c.name for c in active_client.get_collections().collections}
        if target_collection not in existing:
            logger.warning("Qdrant collection '%s' does not exist; run index_codebase first", target_collection)
            return []

        info = active_client.get_collection(target_collection)
        if not _collection_matches_mode(info, active_mode):
            if active_mode == RetrievalMode.HYBRID and _collection_matches_mode(info, RetrievalMode.DENSE):
                logger.warning(
                    "Collection '%s' lacks sparse vectors; falling back to DENSE retrieval until re-indexed",
                    target_collection,
                )
                active_mode = RetrievalMode.DENSE
                active_sparse = None
            else:
                logger.warning(
                    "Collection '%s' schema is incompatible with %s retrieval; run /index first",
                    target_collection,
                    active_mode.value,
                )
                return []

        active_store = QdrantVectorStore(
            client=active_client,
            collection_name=target_collection,
            embedding=active_embedder,
            sparse_embedding=active_sparse,
            retrieval_mode=active_mode,
        )

    info = active_client.get_collection(target_collection)
    total = int(info.points_count or 0)
    if total == 0:
        logger.warning("Qdrant collection '%s' is empty; run index_codebase first", target_collection)
        return []

    logger.info("Retrieving top %d chunks from Qdrant (%s mode) for query: %s", k, active_mode.value, query)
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

    logger.info("Retrieved %d chunks from Qdrant (%s mode)", len(chunks), active_mode.value)
    return chunks
