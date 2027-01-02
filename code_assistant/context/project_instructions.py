from __future__ import annotations

import os
from pathlib import Path

from code_assistant.context.indexers.code_parser import DEFAULT_SKIP_DIRS
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

_INSTRUCTION_CANDIDATES = (
    "CLAUDE.md",
    ".code_assistant/CLAUDE.md",
    "AGENTS.md",
)
_MAX_INSTRUCTIONS_CHARS = 6000


def load_project_instructions(cwd: Path | None = None) -> str:
    """Load workspace CLAUDE.md / AGENTS.md instructions for injection into the system prompt."""
    root = (cwd or Path.cwd()).resolve()
    sections: list[str] = []

    for rel_path in _INSTRUCTION_CANDIDATES:
        candidate = root / rel_path
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as exc:
            logger.warning("Could not read project instructions %s: %s", candidate, exc)
            continue
        if text:
            sections.append(f"--- {rel_path} ---\n{text}")

    if not sections:
        return ""

    combined = "\n\n".join(sections)
    if len(combined) > _MAX_INSTRUCTIONS_CHARS:
        combined = f"{combined[:_MAX_INSTRUCTIONS_CHARS]}\n... (truncated)"
    logger.info("Loaded project instructions from %s", root)
    return f"=== Project Instructions ===\n{combined}"


def generate_project_instructions(cwd: Path | None = None, *, overwrite: bool = False) -> tuple[Path, bool]:
    """Create a starter CLAUDE.md in cwd tailored to detected project manifests."""
    root = (cwd or Path.cwd()).resolve()
    target = root / "CLAUDE.md"
    if target.exists() and not overwrite:
        return target, False

    stack: list[str] = []
    commands: list[str] = []

    if (root / "pyproject.toml").is_file():
        stack.append("Python / Poetry project (`pyproject.toml`)")
        commands.append("- Run tests: `poetry run pytest -v`")
        commands.append("- Run linter: `poetry run ruff check .`")
    elif (root / "requirements.txt").is_file():
        stack.append("Python project (`requirements.txt`)")
        commands.append("- Run tests: `pytest -v`")

    if (root / "package.json").is_file():
        stack.append("Node.js / JavaScript project (`package.json`)")
        commands.append("- Install & test: `npm test` / `npm run build`")

    if (root / "docker-compose.yml").is_file():
        stack.append("Docker Compose services (`docker-compose.yml`)")
        commands.append("- Start services: `docker compose up -d`")

    top_entries: list[str] = []
    try:
        for entry in sorted(os.listdir(root)):
            if entry not in DEFAULT_SKIP_DIRS and not entry.startswith("."):
                top_entries.append(f"`{entry}/`" if (root / entry).is_dir() else f"`{entry}`")
    except OSError:
        pass

    lines = [
        f"# CLAUDE.md — Project Guide (`{root.name}`)",
        "",
        "## Overview",
        *(f"- {item}" for item in (stack or ["General software workspace"])),
        "",
        "## Common Commands",
        *(commands or ["- Inspect files before editing, and run the project's test command after changes."]),
        "",
        "## Workspace Layout",
        f"- Top-level entries: {', '.join(top_entries[:20]) if top_entries else '(empty)'}",
        "",
        "## Coding Conventions",
        "- Read relevant files (`read_file`, `grep_search`, `glob_files`) before editing.",
        "- Prefer targeted `edit_file` changes over rewriting whole files.",
        "- Cite exact file paths, function names, and line numbers when answering.",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Generated CLAUDE.md at %s", target)
    return target, True
