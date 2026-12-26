from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from tree_sitter import Language, Parser
from tree_sitter_language_pack import get_language

from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

# Extension -> tree-sitter-language-pack identifier ("csharp" in 0.13.0).
EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".sh": "bash",
}

TEXT_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".yaml", ".yml", ".json", ".toml"})
ALL_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_LANGUAGE) | TEXT_EXTENSIONS

CHUNK_SIZE = 50
CHUNK_OVERLAP = 10

BLOCK_NODE_TYPES: frozenset[str] = frozenset({
    "function_definition",
    "function_declaration",
    "method_definition",
    "arrow_function",
    "class_definition",
    "class_declaration",
    "method_declaration",
    "constructor_declaration",
    "interface_declaration",
    "function_item",
    "type_declaration",
})

_IDENTIFIER_NODE_TYPES: frozenset[str] = frozenset({
    "identifier",
    "name",
    "property_identifier",
    "type_identifier",
})

# Child wrapper nodes that hold the real identifier in Go/C/C++ declarations.
_WRAPPER_DECLARATOR_TYPES: frozenset[str] = frozenset({
    "function_declarator",
    "pointer_declarator",
    "type_spec",
})

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".chromadb",
    ".qdrant",
    ".memory",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    "node_modules",
    "dist",
    "build",
    "modernize",
})

_thread_local = threading.local()


@dataclass(slots=True)
class ParsedChunk:
    """Single indexed unit extracted from source code or plain text."""

    name: str
    type: str
    content: str
    source: str
    start_line: int
    end_line: int


@cache
def _get_cached_language(language_name: str) -> Language:
    """Load and cache immutable tree-sitter Language bindings once per process."""
    return get_language(language_name)  # type: ignore[arg-type]


def _get_parser(language_name: str) -> Parser:
    """Return a thread-local Parser bound to the cached Language for zero-overhead reuse."""
    parsers: dict[str, Parser] | None = getattr(_thread_local, "parsers", None)
    if parsers is None:
        parsers = {}
        _thread_local.parsers = parsers

    parser = parsers.get(language_name)
    if parser is None:
        parser = Parser(_get_cached_language(language_name))
        parsers[language_name] = parser
    return parser


def parse_file(filepath: str) -> list[ParsedChunk]:
    """Parse a file into AST block chunks or overlapping line-window chunks."""
    path = Path(filepath)
    ext = path.suffix.lower()

    if ext in TEXT_EXTENSIONS:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        if not raw_text.strip():
            logger.debug("Skipping empty text file: %s", filepath)
            return []
        return _chunk_by_lines(raw_text.splitlines(), filepath)

    language_name = EXTENSION_TO_LANGUAGE.get(ext)
    if not language_name:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_bytes = path.read_bytes()
    if not raw_bytes.strip():
        logger.debug("Skipping empty source file: %s", filepath)
        return []

    return _parse_ast(raw_bytes, filepath, language_name)


def _parse_ast(raw_bytes: bytes, filepath: str, language_name: str) -> list[ParsedChunk]:
    """Parse source bytes with tree-sitter and fall back to line chunks if no blocks exist."""
    logger.info("Parsing %s file: %s", language_name, filepath)
    tree = _get_parser(language_name).parse(raw_bytes)
    chunks = _collect_ast_blocks(tree.root_node, raw_bytes, filepath)

    if not chunks:
        logger.warning("No AST blocks found in %s; falling back to sliding window", filepath)
        lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
        return _chunk_by_lines(lines, filepath)

    logger.info("Parsed %d chunks from %s", len(chunks), filepath)
    return chunks


def _collect_ast_blocks(root_node, raw_bytes: bytes, filepath: str) -> list[ParsedChunk]:
    """Iteratively traverse AST top-down without descending into matched blocks."""
    chunks: list[ParsedChunk] = []
    stack = [root_node]

    while stack:
        node = stack.pop()
        if node.type in BLOCK_NODE_TYPES:
            name = _extract_identifier(node, raw_bytes)
            content = raw_bytes[node.start_byte : node.end_byte].decode(
                "utf-8", errors="replace"
            )
            chunk_type = "class" if "class" in node.type else "function"
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1

            chunks.append(
                ParsedChunk(
                    name=name,
                    type=chunk_type,
                    content=content,
                    source=filepath,
                    start_line=start_line,
                    end_line=end_line,
                )
            )
            logger.debug("  Found %s '%s' (lines %d-%d)", chunk_type, name, start_line, end_line)
            continue

        if node.children:
            stack.extend(reversed(node.children))

    return chunks


def _extract_identifier(node, raw_bytes: bytes) -> str:
    """Resolve the declared symbol name of a block node, or fall back to node.type."""
    for child in node.children:
        if child.type in _IDENTIFIER_NODE_TYPES:
            return raw_bytes[child.start_byte : child.end_byte].decode(
                "utf-8", errors="replace"
            )
        if child.type in _WRAPPER_DECLARATOR_TYPES:
            nested = _extract_identifier(child, raw_bytes)
            if nested != child.type:
                return nested
    return node.type


def _chunk_by_lines(lines: list[str], filepath: str) -> list[ParsedChunk]:
    """Split text lines into overlapping fixed-size chunks."""
    if not lines:
        raise ValueError(f"Empty file: {filepath}")

    chunks: list[ParsedChunk] = []
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
    total_lines = len(lines)

    for index, start in enumerate(range(0, total_lines, step)):
        end = min(start + CHUNK_SIZE, total_lines)
        text = "\n".join(lines[start:end]).strip()
        if text:
            chunks.append(
                ParsedChunk(
                    name=f"chunk_{index}",
                    type="block",
                    content=text,
                    source=filepath,
                    start_line=start + 1,
                    end_line=end,
                )
            )
        if end == total_lines:
            break

    logger.info("Parsed %d chunks from %s", len(chunks), filepath)
    return chunks


def get_source_files(
    repo_path: str,
    skip_dirs: list[str] | None = None,
) -> list[str]:
    """Find indexable source/text files under repo_path with in-place directory pruning."""
    skip = set(skip_dirs) if skip_dirs is not None else DEFAULT_SKIP_DIRS
    files: list[str] = []

    for root, dirs, filenames in os.walk(repo_path):
        # Prune skipped directories in place so os.walk never traverses .venv or node_modules.
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() in ALL_EXTENSIONS:
                files.append(os.path.join(root, filename))

    logger.info("Found %d source files in %s", len(files), repo_path)
    return files
