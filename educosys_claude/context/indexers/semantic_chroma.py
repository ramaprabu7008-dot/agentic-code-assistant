from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from educosys_claude.config import config
from educosys_claude.context.indexers.code_parser import ParsedChunk, get_source_files, parse_file
from educosys_claude.llm.factory import get_embedder
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE = 32
_MAX_EMBED_CHARS = 6000


def get_chroma_collection(base_dir: str | Path | None = None) -> chromadb.Collection:
    """Open or create the ChromaDB collection for base_dir (defaults to current working directory)."""
    chroma_cfg = config["chromadb"]
    persist_path = Path(chroma_cfg["persist_dir"])
    if not persist_path.is_absolute():
        root = Path(base_dir).resolve() if base_dir is not None else Path.cwd()
        persist_path = root / persist_path

    chroma_client = chromadb.PersistentClient(path=str(persist_path))
    return chroma_client.get_or_create_collection(name=chroma_cfg["collection_name"])


def _prepare_chunks(
    chunks: list[ParsedChunk],
    max_chars: int = _MAX_EMBED_CHARS,
) -> list[tuple[str, ParsedChunk]]:
    """Generate unique chunk IDs and split oversized chunks to fit embedding limits."""
    prepared: list[tuple[str, ParsedChunk]] = []
    seen_ids: dict[str, int] = {}

    for chunk in chunks:
        text = chunk.content.strip()
        if not text:
            continue

        base_id = f"{chunk.source}::{chunk.name}::{chunk.start_line}"
        parts = (
            [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
            if len(text) > max_chars
            else [text]
        )

        for part_idx, part_text in enumerate(parts):
            candidate = base_id if part_idx == 0 else f"{base_id}::part{part_idx}"
            count = seen_ids.get(candidate, 0)
            seen_ids[candidate] = count + 1
            doc_id = candidate if count == 0 else f"{candidate}#{count}"

            part_chunk = (
                chunk
                if part_idx == 0 and len(parts) == 1
                else ParsedChunk(
                    name=chunk.name,
                    type=chunk.type,
                    content=part_text,
                    source=chunk.source,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                )
            )
            prepared.append((doc_id, part_chunk))

    return prepared


def _flush_batch(
    batch: list[tuple[str, ParsedChunk]],
    embedder: Any,
    collection: chromadb.Collection,
) -> int:
    """Embed a batch of chunks using embed_documents and upsert once into ChromaDB."""
    if not batch:
        return 0

    ids = [doc_id for doc_id, _ in batch]
    documents = [chunk.content for _, chunk in batch]
    metadatas = [
        {
            "source": chunk.source,
            "name": chunk.name,
            "type": chunk.type,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
        }
        for _, chunk in batch
    ]

    embeddings = embedder.embed_documents(documents)
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return len(batch)


def _prune_stale_chunks(
    collection: chromadb.Collection,
    resolved_root: Path,
    current_ids: set[str],
) -> int:
    """Remove stale chunks under resolved_root that are no longer present in the index."""
    if collection.count() == 0:
        return 0

    existing = collection.get(include=["metadatas"])
    ids = existing.get("ids") or []
    metas = existing.get("metadatas") or []

    stale_ids: list[str] = []
    for doc_id, meta in zip(ids, metas, strict=False):
        if doc_id in current_ids:
            continue
        source = (meta or {}).get("source")
        if not source:
            continue
        try:
            if Path(str(source)).resolve().is_relative_to(resolved_root):
                stale_ids.append(doc_id)
        except (OSError, ValueError):
            continue

    for start in range(0, len(stale_ids), 500):
        collection.delete(ids=stale_ids[start : start + 500])

    if stale_ids:
        logger.info("Pruned %d stale chunks under %s", len(stale_ids), resolved_root)
    return len(stale_ids)


def index_codebase(
    repo_path: str,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    *,
    force: bool = False,
    prune_stale: bool = True,
    collection: chromadb.Collection | None = None,
    embedder: Any = None,
) -> chromadb.Collection:
    """Parse source files in repo_path, batch-embed chunks, and store in ChromaDB.

    Skips re-indexing if the target collection already has data unless force=True.
    """
    active_embedder = embedder if embedder is not None else get_embedder()
    target_collection = collection if collection is not None else get_chroma_collection()
    effective_batch_size = max(1, batch_size)

    existing_count = target_collection.count()
    if not force and existing_count > 0:
        logger.info("Loaded existing index with %d chunks", existing_count)
        return target_collection

    resolved_root_path = Path(repo_path).resolve()
    resolved_root = str(resolved_root_path)
    logger.info("Starting semantic indexing of %s", resolved_root)
    files = get_source_files(resolved_root)

    pending: list[tuple[str, ParsedChunk]] = []
    current_ids: set[str] = set()
    upserted = 0

    for filepath in files:
        try:
            chunks = parse_file(filepath)
        except (OSError, SyntaxError, ValueError) as exc:
            logger.error("Skipping %s: %s", filepath, exc)
            continue

        if not chunks:
            continue

        for doc_id, chunk in _prepare_chunks(chunks):
            current_ids.add(doc_id)
            pending.append((doc_id, chunk))
            logger.debug("Indexed %s '%s' from %s", chunk.type, chunk.name, filepath)
            if len(pending) >= effective_batch_size:
                upserted += _flush_batch(pending, active_embedder, target_collection)
                pending.clear()

    if pending:
        upserted += _flush_batch(pending, active_embedder, target_collection)

    if prune_stale:
        _prune_stale_chunks(target_collection, resolved_root_path, current_ids)

    logger.info(
        "Semantic indexing complete (%d chunks upserted). Total chunks: %d",
        upserted,
        target_collection.count(),
    )
    return target_collection


def show_index(collection: chromadb.Collection) -> None:
    """Display all documents stored in the ChromaDB collection."""
    from rich.console import Console
    from rich.markup import escape

    console = Console()
    results = collection.get(include=["documents", "metadatas", "embeddings"])
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []
    embs = results.get("embeddings")
    if embs is None:
        embs = [[] for _ in docs]

    console.print(f"\n[bold]Semantic Index (ChromaDB) - {collection.count()} chunks[/bold]\n")

    for idx, (doc, meta, emb) in enumerate(zip(docs, metas, embs, strict=False)):
        info = meta or {}
        source = escape(str(info.get("source", "?")))
        name = escape(str(info.get("name", "?")))
        chunk_type = escape(str(info.get("type", "?")))
        start_line = info.get("start_line", "?")
        end_line = info.get("end_line", "?")
        code_preview = escape((doc or "")[:300])
        emb_list = emb if isinstance(emb, list) else (emb.tolist() if hasattr(emb, "tolist") else list(emb or []))

        console.print(f"[bold cyan]--- Chunk {idx + 1} -----------------------------------------------[/bold cyan]")
        console.print(f"  File     : {source}")
        console.print(f"  Name     : {name} ({chunk_type})")
        console.print(f"  Lines    : {start_line} - {end_line}")
        if len(emb_list) > 0:
            preview_dims = ", ".join(f"{float(v):.4f}" for v in emb_list[:5])
            console.print(f"  Embedding: [{preview_dims}...] ({len(emb_list)} dims)")
        else:
            console.print("  Embedding: (not stored)")
        console.print(f"  Code     :\n[dim]{code_preview}[/dim]\n")
