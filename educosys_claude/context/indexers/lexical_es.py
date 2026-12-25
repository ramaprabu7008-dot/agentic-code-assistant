from __future__ import annotations

import os
from typing import Any

from elasticsearch import Elasticsearch

from educosys_claude.config import config
from educosys_claude.context.indexers.code_parser import get_source_files, parse_file
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE = 100


def get_es_connection_params(
    url: str | None = None,
    index_name: str | None = None,
) -> tuple[str, str]:
    """Resolve Elasticsearch URL and index name from args, env, or config defaults."""
    es_cfg = config.get("elasticsearch", {})
    resolved_url = url or os.getenv("ELASTICSEARCH_URL") or str(es_cfg.get("url", "http://localhost:9200"))
    resolved_index = index_name or os.getenv("ELASTICSEARCH_INDEX") or str(es_cfg.get("index_name", "codebase"))
    return resolved_url, resolved_index


def get_es_client(url: str | None = None) -> Elasticsearch:
    """Create an Elasticsearch client using resolved connection settings."""
    resolved_url, _ = get_es_connection_params(url=url)
    return Elasticsearch(resolved_url, request_timeout=5)


def _ensure_index(client: Any, index_name: str, *, force: bool) -> bool:
    """Create index if absent (or recreate if force=True). Returns True if populated index kept."""
    exists = bool(client.indices.exists(index=index_name))
    if exists and not force:
        count = int(client.count(index=index_name).get("count", 0))
        if count > 0:
            logger.info("Loaded existing Elasticsearch index '%s' with %d chunks", index_name, count)
            return True
    if exists and force:
        client.indices.delete(index=index_name)
        exists = False

    if not exists:
        mappings = {
            "properties": {
                "source": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                "name": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                "type": {"type": "keyword"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
                "content": {"type": "text"},
            }
        }
        client.indices.create(index=index_name, mappings=mappings)
    return False


def index_codebase(
    repo_path: str,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    *,
    force: bool = False,
    client: Any = None,
    url: str | None = None,
    index_name: str | None = None,
) -> int:
    """Parse repository files and bulk-index chunks into Elasticsearch for lexical search."""
    resolved_url, default_index = get_es_connection_params(url=url, index_name=index_name)
    active_client = client if client is not None else Elasticsearch(resolved_url, request_timeout=5)

    if _ensure_index(active_client, default_index, force=force):
        return int(active_client.count(index=default_index).get("count", 0))

    logger.info("Starting lexical indexing of %s into Elasticsearch index '%s'", repo_path, default_index)
    files = get_source_files(repo_path)

    seen_ids: dict[str, int] = {}
    operations: list[dict[str, Any]] = []
    total_indexed = 0
    effective_batch = max(1, batch_size)

    for filepath in files:
        try:
            chunks = parse_file(filepath)
        except (SyntaxError, ValueError, OSError) as exc:
            logger.error("Skipping %s during ES indexing: %s", filepath, exc)
            continue

        for chunk in chunks:
            base_id = f"{chunk.source}::{chunk.name}::{chunk.start_line}"
            dup = seen_ids.get(base_id, 0)
            seen_ids[base_id] = dup + 1
            doc_id = base_id if dup == 0 else f"{base_id}::dup{dup}"

            operations.append({"index": {"_index": default_index, "_id": doc_id}})
            operations.append(
                {
                    "source": chunk.source,
                    "name": chunk.name,
                    "type": chunk.type,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "content": chunk.content,
                }
            )
            total_indexed += 1

            if len(operations) >= effective_batch * 2:
                active_client.bulk(operations=operations, refresh="wait_for")
                operations.clear()

    if operations:
        active_client.bulk(operations=operations, refresh="wait_for")

    logger.info("Lexical indexing complete in '%s'. Total chunks: %d", default_index, total_indexed)
    return total_indexed
