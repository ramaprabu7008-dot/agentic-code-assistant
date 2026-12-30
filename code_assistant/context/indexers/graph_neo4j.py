from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from code_assistant.config import config
from code_assistant.context.indexers.code_parser import get_source_files, parse_file
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)


def get_neo4j_connection_params(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> tuple[str, str, str]:
    """Resolve Neo4j URI, username, and password from args, env, or config defaults."""
    neo4j_cfg = config.get("neo4j", {})
    resolved_uri = uri or os.getenv("NEO4J_URI") or str(neo4j_cfg.get("uri", "bolt://localhost:7687"))
    resolved_user = user or os.getenv("NEO4J_USERNAME") or str(neo4j_cfg.get("username", "neo4j"))
    resolved_password = password or os.getenv("NEO4J_PASSWORD") or "codeassistant123"
    return resolved_uri, resolved_user, resolved_password


def get_neo4j_driver(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
):
    """Create a Neo4j driver using resolved connection settings."""
    resolved_uri, resolved_user, resolved_password = get_neo4j_connection_params(
        uri=uri,
        user=user,
        password=password,
    )
    return GraphDatabase.driver(resolved_uri, auth=(resolved_user, resolved_password), connection_timeout=5)


def _normalize_rel_path(filepath: str, root: Path) -> str:
    """Return a clean POSIX path relative to root when possible."""
    resolved = Path(filepath).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return Path(filepath).as_posix()


def _extract_python_edges(
    source_text: str,
    rel_path: str,
    known_files: set[str],
    symbols_by_file: dict[str, set[str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Extract local Python module import edges and function call hints via stdlib ast."""
    try:
        tree = ast.parse(source_text, filename=rel_path)
    except SyntaxError:
        return [], []

    import_edges: list[dict[str, str]] = []
    module_candidates: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module_candidates.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            module_candidates.append(node.module)
            if node.names:
                for alias in node.names:
                    module_candidates.append(f"{node.module}.{alias.name}")

    seen_targets: set[str] = set()
    for mod in module_candidates:
        mod_path = mod.replace(".", "/")
        for candidate in (f"{mod_path}.py", f"{mod_path}/__init__.py"):
            if candidate in known_files and candidate != rel_path and candidate not in seen_targets:
                seen_targets.add(candidate)
                import_edges.append({"source_file": rel_path, "target_file": candidate})

    file_symbols = symbols_by_file.get(rel_path, set())
    call_edges: list[dict[str, str]] = []
    seen_calls: set[tuple[str, str]] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            caller_name = node.name
            if file_symbols and caller_name not in file_symbols:
                continue
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    callee = ""
                    if isinstance(inner.func, ast.Name):
                        callee = inner.func.id
                    elif isinstance(inner.func, ast.Attribute):
                        callee = inner.func.attr
                    if callee and callee != caller_name and (caller_name, callee) not in seen_calls:
                        seen_calls.add((caller_name, callee))
                        call_edges.append(
                            {
                                "caller_file": rel_path,
                                "caller_name": caller_name,
                                "callee_name": callee,
                            }
                        )

    return import_edges, call_edges


def extract_code_graph(repo_path: str) -> dict[str, list[dict[str, Any]]]:
    """Extract File nodes, Symbol nodes, IMPORTS edges, and CALLS edges from repo_path."""
    root = Path(repo_path).resolve()
    files = get_source_files(str(root))

    file_nodes: list[dict[str, str]] = []
    symbol_nodes: list[dict[str, Any]] = []
    known_files: set[str] = set()
    symbols_by_file: dict[str, set[str]] = {}

    for filepath in files:
        rel_path = _normalize_rel_path(filepath, root)
        known_files.add(rel_path)
        file_nodes.append({"path": rel_path, "name": Path(rel_path).name})
        try:
            chunks = parse_file(filepath)
        except (SyntaxError, ValueError, OSError) as exc:
            logger.error("Skipping %s during graph extraction: %s", filepath, exc)
            continue

        for chunk in chunks:
            if chunk.type == "block":
                continue
            symbols_by_file.setdefault(rel_path, set()).add(chunk.name)
            symbol_nodes.append(
                {
                    "id": f"{rel_path}::{chunk.name}::{chunk.start_line}",
                    "name": chunk.name,
                    "type": chunk.type,
                    "source": rel_path,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                }
            )

    defined_names = {sym["name"] for sym in symbol_nodes}
    import_edges: list[dict[str, str]] = []
    call_edges: list[dict[str, str]] = []

    for filepath in files:
        if Path(filepath).suffix.lower() != ".py":
            continue
        rel_path = _normalize_rel_path(filepath, root)
        text = Path(filepath).read_text(encoding="utf-8", errors="ignore")
        file_imports, raw_calls = _extract_python_edges(text, rel_path, known_files, symbols_by_file)
        import_edges.extend(file_imports)
        call_edges.extend(edge for edge in raw_calls if edge["callee_name"] in defined_names)

    return {
        "files": file_nodes,
        "symbols": symbol_nodes,
        "imports": import_edges,
        "calls": call_edges,
    }


def index_codebase(
    repo_path: str,
    *,
    force: bool = False,
    driver: Any = None,
) -> dict[str, int]:
    """Extract code structure & dependency edges and store them in Neo4j."""
    active_driver = driver if driver is not None else get_neo4j_driver()
    should_close = driver is None

    try:
        with active_driver.session() as session:
            existing_count = int(session.run("MATCH (f:File) RETURN count(f) AS cnt").single()["cnt"])
            if not force and existing_count > 0:
                sym_count = int(session.run("MATCH (s:Symbol) RETURN count(s) AS cnt").single()["cnt"])
                logger.info("Loaded existing Neo4j graph (%d files, %d symbols)", existing_count, sym_count)
                return {"files": existing_count, "symbols": sym_count, "imports": 0, "calls": 0}

            graph = extract_code_graph(repo_path)
            if force:
                session.run("MATCH (n) DETACH DELETE n")

            if graph["files"]:
                session.run(
                    "UNWIND $rows AS row "
                    "MERGE (f:File {path: row.path}) "
                    "SET f.name = row.name",
                    rows=graph["files"],
                )
            if graph["symbols"]:
                session.run(
                    "UNWIND $rows AS row "
                    "MERGE (s:Symbol {id: row.id}) "
                    "SET s.name = row.name, s.type = row.type, s.source = row.source, "
                    "s.start_line = row.start_line, s.end_line = row.end_line "
                    "WITH s, row "
                    "MATCH (f:File {path: row.source}) "
                    "MERGE (f)-[:DEFINES]->(s)",
                    rows=graph["symbols"],
                )
            if graph["imports"]:
                session.run(
                    "UNWIND $rows AS row "
                    "MATCH (a:File {path: row.source_file}), (b:File {path: row.target_file}) "
                    "MERGE (a)-[:IMPORTS]->(b)",
                    rows=graph["imports"],
                )
            if graph["calls"]:
                session.run(
                    "UNWIND $rows AS row "
                    "MATCH (caller:Symbol {source: row.caller_file, name: row.caller_name}) "
                    "MATCH (callee:Symbol {name: row.callee_name}) "
                    "WHERE caller <> callee "
                    "MERGE (caller)-[:CALLS]->(callee)",
                    rows=graph["calls"],
                )

            counts = {key: len(val) for key, val in graph.items()}
            logger.info("Neo4j graph indexing complete: %s", counts)
            return counts
    finally:
        if should_close:
            active_driver.close()
