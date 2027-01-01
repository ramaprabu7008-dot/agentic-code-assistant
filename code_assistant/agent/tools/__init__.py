from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain.tools import tool

from code_assistant.agent.tools.filesystem_tools import (
    append_file,
    delete_file,
    file_exists,
    list_directory,
    write_file,
)
from code_assistant.agent.tools.terminal_tools import run_command, run_in_directory
from code_assistant.context.indexers.code_parser import get_source_files
from code_assistant.context.retrievers.factory import get_retriever
from code_assistant.context.retrievers.graph_neo4j import retrieve_relations
from code_assistant.context.retrievers.lexical_es import retrieve as retrieve_lexical
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

_MAX_LIST_FILES = 150
_MAX_READ_LINES = 200

__all__ = [
    "append_file",
    "delete_file",
    "file_exists",
    "list_directory",
    "list_files",
    "query_code_graph",
    "read_file",
    "run_command",
    "run_in_directory",
    "search_codebase",
    "search_exact",
    "write_file",
]


def _resolve_workspace_path(raw_path: str) -> Path | None:
    """Resolve raw_path safely inside the active working directory."""
    workspace = Path.cwd().resolve()
    candidate = Path(raw_path.strip() or ".").expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
    if resolved == workspace or resolved.is_relative_to(workspace):
        return resolved
    return None


def _format_chunk(chunk: dict[str, Any]) -> str:
    """Format a retrieved code chunk into readable LLM context."""
    return (
        f"File: {chunk['source']} (lines {chunk['start_line']}-{chunk['end_line']})\n"
        f"Type: {chunk['type']} - {chunk['name']}\n"
        f"Code:\n{chunk['content']}\n"
    )


@tool
def search_codebase(query: str) -> str:
    """Search the codebase semantically for relevant classes, functions, or logic.
    Use this tool whenever you need to find code related to a question.
    """
    logger.info("Tool called: search_codebase with query: %s", query)
    chunks = get_retriever()(query, k=5)

    if not chunks:
        return "No relevant code found."

    return "\n---\n".join(_format_chunk(chunk) for chunk in chunks)


@tool
def list_files(directory: str = ".") -> str:
    """List source files in the LOCAL workspace only (never use for remote GitHub owner/repo)."""
    logger.info("Tool called: list_files for directory: %s", directory)
    if "://" in directory or directory.lower().startswith("github"):
        return (
            f"'{directory}' looks like a remote repository. "
            "Use the GitHub MCP tool get_file_contents(owner, repo, path='') instead of list_files."
        )
    target = _resolve_workspace_path(directory)
    if target is None:
        return f"Access denied: path '{directory}' is outside the current workspace."
    if not target.is_dir():
        return f"Directory not found: {directory}"

    workspace = Path.cwd().resolve()
    files = get_source_files(str(target))
    if not files:
        return f"No source files found in '{directory}'."

    rel_paths = [str(Path(path).resolve().relative_to(workspace)) for path in files[:_MAX_LIST_FILES]]
    if len(files) > _MAX_LIST_FILES:
        rel_paths.append(f"... ({len(files) - _MAX_LIST_FILES} more files omitted)")
    return "\n".join(rel_paths)


@tool
def read_file(filepath: str, start_line: int = 1, end_line: int = 120) -> str:
    """Read numbered lines from a source file inside the workspace (max 200 lines per call)."""
    logger.info("Tool called: read_file for %s (%s-%s)", filepath, start_line, end_line)
    target = _resolve_workspace_path(filepath)
    if target is None:
        return f"Access denied: path '{filepath}' is outside the current workspace."
    if not target.is_file():
        return f"File not found: {filepath}"

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return f"File is empty: {filepath}"

    safe_start = max(1, int(start_line))
    requested_end = max(safe_start, int(end_line))
    safe_end = min(len(lines), requested_end, safe_start + _MAX_READ_LINES - 1)
    if safe_start > len(lines):
        return f"Requested start_line {safe_start} exceeds file length ({len(lines)} lines)."

    numbered = [f"{idx:4d} | {lines[idx - 1]}" for idx in range(safe_start, safe_end + 1)]
    header = f"File: {filepath} (lines {safe_start}-{safe_end} of {len(lines)})"
    return f"{header}\n" + "\n".join(numbered)


@tool
def search_exact(query: str) -> str:
    """Search for exact symbol names, error strings, config keys, or keywords using Elasticsearch."""
    logger.info("Tool called: search_exact with query: %s", query)
    chunks = retrieve_lexical(query, k=5)
    if not chunks:
        return "No exact matches found in Elasticsearch (index may be empty or service stopped)."
    return "\n---\n".join(_format_chunk(chunk) for chunk in chunks)


@tool
def query_code_graph(symbol_or_file: str) -> str:
    """Look up file imports, defined symbols, outgoing calls, and callers in the Neo4j code graph."""
    logger.info("Tool called: query_code_graph with target: %s", symbol_or_file)
    data = retrieve_relations(symbol_or_file)
    if not data:
        return f"No code graph relationships found for '{symbol_or_file}'."

    lines: list[str] = []
    for sym in data.get("symbols", []):
        lines.append(
            f"Symbol: {sym['name']} ({sym['type']}) in {sym['source']} ({sym['start_line']}-{sym['end_line']})"
        )
        if sym.get("calls"):
            lines.append(f"  Calls    : {', '.join(sym['calls'])}")
        if sym.get("called_by"):
            lines.append(f"  Called by: {', '.join(sym['called_by'])}")

    for file_info in data.get("files", []):
        lines.append(f"File: {file_info['path']}")
        if file_info.get("defines"):
            lines.append(f"  Defines    : {', '.join(file_info['defines'])}")
        if file_info.get("imports"):
            lines.append(f"  Imports    : {', '.join(file_info['imports'])}")
        if file_info.get("imported_by"):
            lines.append(f"  Imported by: {', '.join(file_info['imported_by'])}")

    return "\n".join(lines)
