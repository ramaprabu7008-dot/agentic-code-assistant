from __future__ import annotations

from pathlib import Path

from langchain.tools import tool

from code_assistant.config import config
from code_assistant.observability.logger import get_logger
from code_assistant.skills.registry import SkillNotFoundError, SkillRegistry

logger = get_logger(__name__)

DEFAULT_SKILLS_DIR = ".code_assistant/skills"

# ------------------------------------------------------------------------------
# Singleton registry
# ------------------------------------------------------------------------------
# One SkillRegistry instance is shared per resolved target skills directory.
# It is created lazily on the first call to get_registry() - not at import time -
# so Path.cwd() resolves to the target project directory rather than package import cwd.
#
# State transitions:
#   None ---(first call to get_registry())---> SkillRegistry (loaded)
#                                                |
#                               all subsequent calls return this same instance
# ------------------------------------------------------------------------------
_registry: SkillRegistry | None = None


def _resolve_skills_dir() -> Path:
    """Resolve configured skills.skills_dir relative to the active working directory."""
    skills_cfg = config.get("skills")
    raw_dir = skills_cfg.get("skills_dir") if isinstance(skills_cfg, dict) else None
    target_dir = str(raw_dir).strip() if raw_dir else DEFAULT_SKILLS_DIR
    return (Path.cwd() / target_dir).resolve()


def reset_registry() -> None:
    """Clear the cached SkillRegistry instance so the next lookup reloads from disk."""
    global _registry
    _registry = None


def get_registry() -> SkillRegistry:
    """Return the process-wide SkillRegistry, initializing it lazily on first call.

    skills_dir resolution order:
      1. Read "skills.skills_dir" from config.yaml -> e.g. ".code_assistant/skills"
      2. Resolve relative to Path.cwd()             -> the target project root
    """
    global _registry
    skills_dir = _resolve_skills_dir()
    if _registry is None or _registry._skills_dir != skills_dir:
        _registry = SkillRegistry(skills_dir)
        _registry.load()
        logger.info("SkillRegistry initialized from: %s", skills_dir)
    return _registry


# ------------------------------------------------------------------------------
# Called by factory.py at agent build time (not a tool - plain function)
# ------------------------------------------------------------------------------
def build_skills_prompt() -> str:
    """Trigger registry initialization and return the metadata-only Tier 1 prompt snippet."""
    return get_registry().build_skills_prompt()


# ------------------------------------------------------------------------------
# Agent-callable tool (registered in factory.py tools list)
# ------------------------------------------------------------------------------
@tool
def load_skill(name: str) -> str:
    """Load the full instructions for a skill by name.

    Call this when the user's request matches one of the skills listed in your system prompt.
    Returns the skill's step-by-step instructions and lists any available support files
    (scripts, templates, resources) that you can read using the read_file tool.
    """
    # Three-tier disclosure for a single query:
    #   Tier 1 - system prompt: name + description (always present, compact)
    #   Tier 2 - this tool call: full SKILL.md body + support file paths (on demand)
    #   Tier 3 - read_file():    individual support files (only if instructions require them)
    cleaned_name = name.strip()
    logger.info("Tool called: load_skill('%s')", cleaned_name)
    try:
        return get_registry().load_skill(cleaned_name)
    except SkillNotFoundError as exc:
        # Return the error as plain text so the agent can recover gracefully.
        return str(exc)
