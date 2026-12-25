from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, SparseVectorParams, VectorParams

from educosys_claude.config import config
from educosys_claude.context.indexers.semantic_qdrant import (
    _build_documents,
    get_qdrant_client,
    get_qdrant_connection_params,
)
from educosys_claude.llm.factory import get_embedder
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE = 50

RETRIEVAL_MODE_MAP: dict[str, RetrievalMode] = {
    "dense": RetrievalMode.DENSE,
    "sparse": RetrievalMode.SPARSE,
    "hybrid": RetrievalMode.HYBRID,
}


def get_retrieval_mode(mode_override: str | None = None) -> RetrievalMode:
    """Resolve Qdrant RetrievalMode from explicit override or config['vector_store']['retrieval_mode']."""
    raw = (
        mode_override
        if mode_override is not None
        else str(config.get("vector_store", {}).get("retrieval_mode", "hybrid"))
    )
    cleaned = raw.strip().lower()
    if cleaned not in RETRIEVAL_MODE_MAP:
        raise ValueError(f"Unsupported retrieval_mode: {raw!r} (expected dense, sparse, or hybrid)")
    return RETRIEVAL_MODE_MAP[cleaned]


def _resolve_fastembed_cache_dir() -> str | None:
    """Keep FastEmbed BM25 downloads off C: drive when FASTEMBED_CACHE_PATH or D:\\appdata exists."""
    env_cache = os.getenv("FASTEMBED_CACHE_PATH", "").strip()
    if env_cache:
        return env_cache
    d_appdata = Path("D:/appdata")
    if d_appdata.is_dir():
        target = d_appdata / "fastembed"
        target.mkdir(parents=True, exist_ok=True)
        return str(target)
    return None


@lru_cache(maxsize=2)
def get_sparse_embedder(model_name: str = "Qdrant/bm25") -> FastEmbedSparse:
    """Create and cache the FastEmbed BM25 sparse embedding encoder."""
    cache_dir = _resolve_fastembed_cache_dir()
    if cache_dir:
        return FastEmbedSparse(model_name=model_name, cache_dir=cache_dir)
    return FastEmbedSparse(model_name=model_name)


def _collection_matches_mode(info: Any, retrieval_mode: RetrievalMode) -> bool:
    """Check whether an existing Qdrant collection has the vectors required by retrieval_mode."""
    params = getattr(getattr(info, "config", None), "params", None)
    if params is None:
        return False

    vectors_cfg = getattr(params, "vectors", None)
    sparse_cfg = getattr(params, "sparse_vectors", None)

    needs_dense = retrieval_mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID)
    needs_sparse = retrieval_mode in (RetrievalMode.SPARSE, RetrievalMode.HYBRID)

    has_dense = (
        isinstance(vectors_cfg, dict) and QdrantVectorStore.VECTOR_NAME in vectors_cfg
    ) or (vectors_cfg is not None and not isinstance(vectors_cfg, dict) and QdrantVectorStore.VECTOR_NAME == "")
    has_sparse = isinstance(sparse_cfg, dict) and QdrantVectorStore.SPARSE_VECTOR_NAME in sparse_cfg

    if needs_dense and not has_dense:
        return False
    return not (needs_sparse and not has_sparse)


def index_codebase(
    repo_path: str,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    *,
    force: bool = False,
    client: QdrantClient | None = None,
    embedder: Any = None,
    sparse_embedder: Any = None,
    retrieval_mode: RetrievalMode | None = None,
    url: str | None = None,
    api_key: str | None = None,
    collection_name: str | None = None,
) -> QdrantVectorStore:
    """Parse source files, embed with dense + sparse BM25 vectors, and store in Qdrant.

    Skips indexing if the collection already has matching vector config and points unless force=True.
    """
    active_mode = retrieval_mode if retrieval_mode is not None else get_retrieval_mode()
    active_embedder = (
        embedder
        if embedder is not None
        else (get_embedder() if active_mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID) else None)
    )
    active_sparse = (
        sparse_embedder
        if sparse_embedder is not None
        else (get_sparse_embedder() if active_mode in (RetrievalMode.SPARSE, RetrievalMode.HYBRID) else None)
    )

    resolved_url, resolved_key, default_collection = get_qdrant_connection_params(url=url, api_key=api_key)
    target_collection = collection_name or default_collection
    active_client = client if client is not None else get_qdrant_client(url=resolved_url, api_key=resolved_key)

    existing = {c.name for c in active_client.get_collections().collections}
    needs_rebuild = force

    if not force and target_collection in existing:
        info = active_client.get_collection(target_collection)
        if not _collection_matches_mode(info, active_mode):
            logger.info(
                "Qdrant collection '%s' schema does not match %s mode; rebuilding collection",
                target_collection,
                active_mode.value,
            )
            needs_rebuild = True
        elif info.points_count and info.points_count > 0:
            logger.info(
                "Loaded existing %s Qdrant index with %d chunks",
                active_mode.value,
                info.points_count,
            )
            return QdrantVectorStore(
                client=active_client,
                collection_name=target_collection,
                embedding=active_embedder,
                sparse_embedding=active_sparse,
                retrieval_mode=active_mode,
            )

    logger.info(
        "Starting %s Qdrant indexing of %s into collection '%s'",
        active_mode.value,
        repo_path,
        target_collection,
    )
    docs, ids = _build_documents(repo_path)

    if needs_rebuild and target_collection in existing:
        active_client.delete_collection(collection_name=target_collection)
        existing.remove(target_collection)

    if target_collection not in existing:
        vectors_config: dict[str, VectorParams] = {}
        sparse_vectors_config: dict[str, SparseVectorParams] = {}

        if active_mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
            probe_dim = len(active_embedder.embed_query("dimension probe"))
            vectors_config[QdrantVectorStore.VECTOR_NAME] = VectorParams(
                size=probe_dim,
                distance=Distance.COSINE,
            )
        if active_mode in (RetrievalMode.SPARSE, RetrievalMode.HYBRID):
            sparse_vectors_config[QdrantVectorStore.SPARSE_VECTOR_NAME] = SparseVectorParams()

        active_client.create_collection(
            collection_name=target_collection,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config or None,
        )

    vector_store = QdrantVectorStore(
        client=active_client,
        collection_name=target_collection,
        embedding=active_embedder,
        sparse_embedding=active_sparse,
        retrieval_mode=active_mode,
    )
    if docs:
        vector_store.add_documents(docs, ids=ids, batch_size=batch_size)

    logger.info("Hybrid indexing complete (%s mode). Total chunks: %d", active_mode.value, len(docs))
    return vector_store


def show_index(vector_store: QdrantVectorStore) -> None:
    """Display all documents stored in the Qdrant hybrid collection."""
    from rich.console import Console
    from rich.markup import escape

    console = Console()
    client = vector_store.client
    collection_name = getattr(vector_store, "collection_name", None) or config["qdrant"]["collection_name"]

    points: list[Any] = []
    offset: Any = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            with_payload=True,
            with_vectors=False,
            limit=500,
            offset=offset,
        )
        points.extend(batch)
        if offset is None:
            break

    console.print(f"\n[bold]Hybrid Index (Qdrant) - {len(points)} chunks[/bold]\n")

    for idx, point in enumerate(points):
        payload = point.payload or {}
        meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload
        content = str(payload.get("page_content", ""))

        source = escape(str(meta.get("source", "unknown")))
        name = escape(str(meta.get("name", "unknown")))
        chunk_type = escape(str(meta.get("type", "unknown")))
        start_line = meta.get("start_line", "?")
        end_line = meta.get("end_line", "?")

        console.print(f"[bold cyan]--- Chunk {idx + 1} -----------------------------------------------[/bold cyan]")
        console.print(f"  File  : {source}")
        console.print(f"  Name  : {name} ({chunk_type})")
        console.print(f"  Lines : {start_line} - {end_line}")
        console.print(f"  Code  :\n[dim]{escape(content[:300])}[/dim]\n")
