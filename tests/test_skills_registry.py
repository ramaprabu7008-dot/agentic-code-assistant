from pathlib import Path

import pytest

from code_assistant.skills.registry import (
    SkillNotFoundError,
    SkillRegistry,
    _parse_skill_file,
    _parse_yaml,
)


def test_skill_registry_missing_dir(tmp_path: Path):
    registry = SkillRegistry(tmp_path / "missing_skills")
    registry.load()
    assert registry.skill_names == []
    assert registry.build_skills_prompt() == ""
    with pytest.raises(SkillNotFoundError, match="Available skills: none"):
        registry.load_skill("python_debug")


def test_skill_registry_load_prompt_and_support_files(tmp_path: Path):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()

    # Top-level stray file and directory without SKILL.md must be skipped
    (skills_dir / "README.txt").write_text("stray", encoding="utf-8")
    (skills_dir / "incomplete_skill").mkdir()

    # Valid skill with YAML frontmatter + scripts/templates/resources
    debug_dir = skills_dir / "python_debug"
    (debug_dir / "scripts").mkdir(parents=True)
    (debug_dir / "resources").mkdir(parents=True)
    (debug_dir / "SKILL.md").write_text(
        "---\n"
        "name: python_debug\n"
        "description: Debug Python errors and tracebacks\n"
        "when_to_use: error, traceback, exception\n"
        "---\n"
        "You are an expert Python debugger.\n"
        "Follow these exact steps.",
        encoding="utf-8",
    )
    script_file = debug_dir / "scripts" / "run_debugger.py"
    script_file.write_text("print('debug')\n", encoding="utf-8")
    resource_file = debug_dir / "resources" / "common_errors.md"
    resource_file.write_text("# Common Errors\n", encoding="utf-8")

    # Skill without frontmatter falls back to folder name
    plain_dir = skills_dir / "write_tests"
    plain_dir.mkdir()
    (plain_dir / "SKILL.md").write_text("Generate pytest unit tests cleanly.", encoding="utf-8")

    registry = SkillRegistry(skills_dir)
    registry.load()

    assert registry.skill_names == ["python_debug", "write_tests"]

    prompt = registry.build_skills_prompt()
    assert "=== Available Skills ===" in prompt
    assert "- python_debug: Debug Python errors and tracebacks | when_to_use: error, traceback, exception" in prompt
    assert "- write_tests: No description provided." in prompt
    assert "call load_skill(name)" in prompt
    # Progressive disclosure: full instructions must NOT appear in startup prompt
    assert "You are an expert Python debugger." not in prompt

    loaded_debug = registry.load_skill("python_debug")
    assert loaded_debug.startswith("You are an expert Python debugger.")
    assert "--- Support Files Available ---" in loaded_debug
    assert str(script_file) in loaded_debug
    assert str(resource_file) in loaded_debug
    assert "SKILL.md" not in loaded_debug.split("--- Support Files Available ---", 1)[1]

    loaded_plain = registry.load_skill("write_tests")
    assert loaded_plain == "Generate pytest unit tests cleanly."

    with pytest.raises(SkillNotFoundError, match="python_debug, write_tests"):
        registry.load_skill("unknown_skill")


def test_skill_frontmatter_and_yaml_fallback(tmp_path: Path):
    no_body = tmp_path / "SKILL.md"
    no_body.write_text("---\nname: empty_body\ndescription: Only header\n---\n", encoding="utf-8")
    meta, body = _parse_skill_file(no_body)
    assert meta["name"] == "empty_body"
    assert body == ""

    assert _parse_yaml("- not-a-mapping") == {}


def test_skill_tools_singleton_prompt_and_graceful_error(tmp_path: Path, monkeypatch):
    from code_assistant.skills import skill_tools

    skills_dir = tmp_path / ".code_assistant" / "skills" / "refactor_clean"
    (skills_dir / "scripts").mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        "---\n"
        "name: refactor_clean\n"
        "description: Extract duplicated helpers safely\n"
        "when_to_use: duplicate, refactor\n"
        "---\n"
        "1. Inspect call sites before extracting.",
        encoding="utf-8",
    )
    helper = skills_dir / "scripts" / "check.py"
    helper.write_text("print('ok')\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(skill_tools.config, "skills", {"skills_dir": ".code_assistant/skills"})
    skill_tools.reset_registry()

    try:
        first = skill_tools.get_registry()
        second = skill_tools.get_registry()
        assert first is second

        prompt = skill_tools.build_skills_prompt()
        assert "=== Available Skills ===" in prompt
        assert "- refactor_clean: Extract duplicated helpers safely" in prompt
        assert "1. Inspect call sites before extracting." not in prompt

        loaded = skill_tools.load_skill.invoke({"name": " refactor_clean "})
        assert "1. Inspect call sites before extracting." in loaded
        assert str(helper.resolve()) in loaded

        missing_msg = skill_tools.load_skill.invoke({"name": "missing_skill"})
        assert "Skill 'missing_skill' not found." in missing_msg
        assert "refactor_clean" in missing_msg
    finally:
        skill_tools.reset_registry()
