from __future__ import annotations

from typing import Any

from educosys_claude.context.indexers.graph_neo4j import get_neo4j_driver
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def retrieve_relations(
    symbol_or_file: str,
    *,
    limit: int = 20,
    driver: Any = None,
) -> dict[str, Any]:
    """Query Neo4j for symbols, outgoing calls, incoming callers, and file imports."""
    cleaned = symbol_or_file.strip()
    if not cleaned:
        return {}

    should_close = driver is None
    active_driver = driver
    try:
        if active_driver is None:
            active_driver = get_neo4j_driver()

        with active_driver.session() as session:
            symbol_rows = list(
                session.run(
                    "MATCH (s:Symbol) "
                    "WHERE toLower(s.name) CONTAINS toLower($q) "
                    "OPTIONAL MATCH (s)-[:CALLS]->(callee:Symbol) "
                    "OPTIONAL MATCH (caller:Symbol)-[:CALLS]->(s) "
                    "RETURN s.name AS name, s.type AS type, s.source AS source, "
                    "s.start_line AS start_line, s.end_line AS end_line, "
                    "collect(DISTINCT callee.name) AS calls, "
                    "collect(DISTINCT caller.name) AS called_by "
                    "LIMIT $limit",
                    q=cleaned,
                    limit=limit,
                )
            )
            file_rows = list(
                session.run(
                    "MATCH (f:File) "
                    "WHERE toLower(f.path) CONTAINS toLower($q) OR toLower(f.name) CONTAINS toLower($q) "
                    "OPTIONAL MATCH (f)-[:IMPORTS]->(imp:File) "
                    "OPTIONAL MATCH (by:File)-[:IMPORTS]->(f) "
                    "OPTIONAL MATCH (f)-[:DEFINES]->(def_sym:Symbol) "
                    "RETURN f.path AS path, "
                    "collect(DISTINCT imp.path) AS imports, "
                    "collect(DISTINCT by.path) AS imported_by, "
                    "collect(DISTINCT def_sym.name) AS defines "
                    "LIMIT $limit",
                    q=cleaned,
                    limit=limit,
                )
            )

        symbols = [
            {
                "name": r["name"],
                "type": r["type"],
                "source": r["source"],
                "start_line": r["start_line"],
                "end_line": r["end_line"],
                "calls": [c for c in (r["calls"] or []) if c],
                "called_by": [c for c in (r["called_by"] or []) if c],
            }
            for r in symbol_rows
        ]
        files = [
            {
                "path": r["path"],
                "imports": [p for p in (r["imports"] or []) if p],
                "imported_by": [p for p in (r["imported_by"] or []) if p],
                "defines": [d for d in (r["defines"] or []) if d],
            }
            for r in file_rows
        ]
        if not symbols and not files:
            return {}
        return {"symbols": symbols, "files": files}
    except Exception as exc:
        logger.warning("Neo4j graph lookup unavailable: %s", exc)
        return {}
    finally:
        if should_close and active_driver is not None:
            active_driver.close()
