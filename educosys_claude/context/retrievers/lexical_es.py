from __future__ import annotations

from typing import Any

from educosys_claude.context.indexers.lexical_es import get_es_client, get_es_connection_params
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def retrieve(
    query: str,
    k: int = 5,
    *,
    client: Any = None,
    url: str | None = None,
    index_name: str | None = None,
) -> list[dict[str, Any]]:
    """Run keyword/lexical search against Elasticsearch and return ranked code chunks."""
    cleaned = query.strip()
    if not cleaned or k <= 0:
        return []

    _, target_index = get_es_connection_params(url=url, index_name=index_name)
    try:
        active_client = client if client is not None else get_es_client(url=url)
        if not active_client.indices.exists(index=target_index):
            logger.warning("Elasticsearch index '%s' does not exist; run indexing first", target_index)
            return []

        response = active_client.search(
            index=target_index,
            query={
                "multi_match": {
                    "query": cleaned,
                    "fields": ["name^3", "source^2", "content"],
                    "type": "best_fields",
                }
            },
            size=k,
        )
    except Exception as exc:
        logger.warning("Elasticsearch lexical search unavailable: %s", exc)
        return []

    hits = (response.get("hits") or {}).get("hits") or []
    results: list[dict[str, Any]] = []
    for hit in hits:
        src = hit.get("_source") or {}
        results.append(
            {
                "content": str(src.get("content", "")),
                "source": str(src.get("source", "")),
                "name": str(src.get("name", "")),
                "type": str(src.get("type", "")),
                "start_line": int(src.get("start_line", 0) or 0),
                "end_line": int(src.get("end_line", 0) or 0),
                "score": float(hit.get("_score") or 0.0),
            }
        )
    logger.info("Elasticsearch retrieved %d lexical chunks", len(results))
    return results
