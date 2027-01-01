from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

# Every skill package must have this file at its root.
# Folders inside skills_dir that lack this file are skipped entirely.
SKILL_FILENAME = "SKILL.md"


class SkillNotFoundError(Exception):
    pass


class SkillRegistry:
    """Owns the in-memory catalog of all skills found in skills_dir.

    Expected layout on disk:
        skills_dir/
            python_debug/
                SKILL.md        <- required - frontmatter + instructions
                scripts/        <- optional - executable helpers
                templates/      <- optional - output templates
                resources/      <- optional - reference docs
            write_tests/
                SKILL.md
                templates/
                    pytest_template.py

    After calling load(), the internal _skills dict looks like:
        {
            "python_debug": {
                "meta": {"name": "python_debug", "description": "...", ...},
                "body": "You are an expert Python debugger. Follow these steps...",
                "skill_dir": Path(".code_assistant/skills/python_debug"),
            },
            "write_tests": {
                "meta": {"name": "write_tests", "description": "...", ...},
                "body": "Generate pytest unit tests...",
                "skill_dir": Path(".code_assistant/skills/write_tests"),
            },
        }

    "meta" is parsed from the YAML frontmatter block (name, description, when_to_use, ...).
    "body" is everything after the frontmatter - the actual instructions sent to the LLM.
    "skill_dir" is kept so we can later discover support files inside that folder.
    """

    def __init__(self, skills_dir: Path) -> None:
        self._skills_dir = skills_dir
        self._skills: dict[str, dict[str, Any]] = {}  # populated by load()

    # ------------------------------------------------------------------
    # Startup: scan disk and populate _skills
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Walk skills_dir and parse every SKILL.md found.

        Called once at agent startup via get_registry() in skill_tools.py.
        Safe to call again to hot-reload if skills change on disk.
        """
        self._skills.clear()

        if not self._skills_dir.exists():
            logger.warning("skills_dir not found: %s. No skills loaded.", self._skills_dir)
            return

        for skill_dir in sorted(self._skills_dir.iterdir(), key=lambda p: p.name):
            if not skill_dir.is_dir():
                continue  # skip stray files at the top level of skills_dir

            skill_file = skill_dir / SKILL_FILENAME
            if not skill_file.exists():
                logger.warning("Skipping %s: no SKILL.md found", skill_dir.name)
                continue

            try:
                meta, body = _parse_skill_file(skill_file)
                # Use "name" from frontmatter if declared; fall back to the folder name.
                # This means the folder name and the frontmatter name should match,
                # but the frontmatter value is what the agent will refer to.
                raw_name = meta.get("name")
                name = str(raw_name).strip() if raw_name else skill_dir.name
                self._skills[name] = {
                    "meta": meta,  # dict of frontmatter fields
                    "body": body,  # raw instruction text (sent to LLM on activation)
                    "skill_dir": skill_dir,  # kept for support file discovery
                }
                logger.info("Loaded skill: %s", name)
            except Exception as exc:
                logger.error("Failed to load skill from %s: %s", skill_dir.name, exc)

    # ------------------------------------------------------------------
    # Called at agent build time -> injected into SYSTEM_PROMPT
    # ------------------------------------------------------------------

    def build_skills_prompt(self) -> str:
        """Return a compact string appended to the agent's SYSTEM_PROMPT at startup.

        ONLY includes metadata (name, description, when_to_use) - NOT the full
        skill body. This keeps the system prompt small. The agent loads full
        instructions on demand by calling the load_skill tool (progressive disclosure).
        """
        if not self._skills:
            return ""

        lines = ["=== Available Skills ==="]
        for name, skill in self._skills.items():
            meta = skill["meta"]
            description = meta.get("description", "No description provided.")
            when_to_use = meta.get("when_to_use", "")
            line = f"- {name}: {description}"
            if when_to_use:
                line += f" | when_to_use: {when_to_use}"
            lines.append(line)

        # This sentence teaches the agent when and how to act when it recognises a skill.
        lines.append(
            "\nWhen the user's request matches a skill, call load_skill(name) "
            "to get the full instructions before proceeding."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Called at query time -> triggered by the agent via the load_skill tool
    # ------------------------------------------------------------------

    def load_skill(self, name: str) -> str:
        """Return the full SKILL.md body for the named skill, plus support file paths."""
        if name not in self._skills:
            available = ", ".join(self._skills.keys()) or "none"
            raise SkillNotFoundError(
                f"Skill '{name}' not found. Available skills: {available}"
            )

        skill = self._skills[name]
        body: str = skill["body"]
        skill_dir: Path = skill["skill_dir"]

        # Discover support files and append their paths to the response.
        # The agent can then call read_file() on whichever ones are relevant.
        support_files = _list_support_files(skill_dir)
        result = body
        if support_files:
            result += "\n\n--- Support Files Available ---\n"
            result += "\n".join(f"  {p}" for p in support_files)
            result += (
                "\nYou can read any of these files using the read_file tool "
                "if the skill instructions reference them."
            )

        return result

    @property
    def skill_names(self) -> list[str]:
        return list(self._skills.keys())


# ----------------------------------------------------------------------
# Module-level helpers (private to this file)
# ----------------------------------------------------------------------


def _parse_skill_file(path: Path) -> tuple[dict[str, Any], str]:
    """Read a SKILL.md and split it into (frontmatter_dict, body_str)."""
    text = path.read_text(encoding="utf-8")

    match = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n(.*)|$)", text, re.DOTALL)
    if not match:
        # No frontmatter block found - body is the whole file.
        return {}, text.strip()

    frontmatter_str = match.group(1)  # raw YAML text between the --- markers
    body = (match.group(2) or "").strip()  # everything after the closing ---
    meta = _parse_yaml(frontmatter_str)
    return meta, body


def _parse_yaml(text: str) -> dict[str, Any]:
    """Parse the frontmatter YAML string into a dict."""
    try:
        import yaml  # already present - loaded by config.py at startup

        parsed = yaml.safe_load(text)
        return parsed if isinstance(parsed, dict) else {}
    except ImportError:
        pass

    # Minimal fallback for flat key: value frontmatter
    result: dict[str, Any] = {}
    for line in text.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            result[key.strip()] = value.strip()
    return result


def _list_support_files(skill_dir: Path) -> list[str]:
    """Return the paths of every file inside the skill folder except SKILL.md."""
    files: list[str] = []
    for f in sorted(skill_dir.rglob("*")):
        if f.is_file() and f.name != SKILL_FILENAME:
            files.append(str(f))
    return files
