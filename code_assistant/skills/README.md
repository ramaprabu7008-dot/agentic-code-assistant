# Skills Architecture (`code_assistant/skills`)

> **TL;DR:** Instead of stuffing every skill manual into the LLM system prompt up front, `code_assistant` uses **3-Tier Progressive Disclosure (Lazy Loading)**: show only compact **skill titles & summaries** at startup, load **full instructions** on demand when a query matches, and read **support scripts/files** only if the instructions require them.

---

## Architecture Diagram (End-to-End Flow)

```mermaid
flowchart TD
    Cfg["config.yaml (skills.skills_dir)"] -->|"default: .code_assistant/skills"| Reg["skill_tools.get_registry()"]
    Disk["Disk: .code_assistant/skills/*/SKILL.md + scripts/"] -->|"1. Startup Scan: SkillRegistry.load()"| Reg
    Reg -->|"Stores meta, body, skill_dir in RAM (_skills)"| Build["factory.py: build_agent()"]

    Build -->|"2. Tier 1 Menu: build_skills_prompt()"| Sys["SYSTEM_PROMPT (name + description + when_to_use)"]
    User["Developer Question"] --> LLM["LangChain Agent (LLM)"]
    Sys --> LLM

    LLM -->|"No skill match"| Normal["Normal RAG / Workspace Tools"]
    LLM -->|"Match found -> load_skill(name)"| Tool["skill_tools.load_skill()"]

    Tool -->|"3. Tier 2 Load: registry.load_skill()"| Body["Full SKILL.md Body + Support File Paths"]
    Body --> LLM

    LLM -->|"4. Tier 3 Optional: read_file(path)"| Scripts["Support Scripts / Templates / Resources"]
    Scripts --> LLM
    Normal --> Ans["Final Answer"]
    LLM --> Ans
```

---

## Step-by-Step Rough Flow (Quick Reference)

```text
[1] App Start (agent/factory.py: build_agent)
      └── calls skill_tools.build_skills_prompt()
            └── get_registry() reads config.yaml -> ".code_assistant/skills"
                  └── SkillRegistry.load() scans disk -> saves meta + body in RAM (_skills)
            └── returns Tier 1 Menu (name + description + when_to_use) -> SYSTEM_PROMPT

[2] User Asks a Question
      └── LLM inspects the compact Tier 1 Menu in SYSTEM_PROMPT
            ├── No match -> Uses regular RAG/file tools (0 extra skill tokens spent)
            └── Matches  -> Calls agent tool: load_skill(name)

[3] Tier 2 On-Demand Load (skill_tools.load_skill -> registry.load_skill)
      └── Returns full SKILL.md body + discovered support file paths from RAM
      └── Unknown name raises SkillNotFoundError -> caught and returned as readable text

[4] Tier 3 Support Files (Optional -> filesystem_tools.read_file)
      └── Only if the skill body instructs reading a helper file, LLM calls read_file(path)
      └── Produces the grounded final answer for the user
```

---

## 3-Tier Progressive Disclosure Breakdown

| Tier | When It Runs | What Gets Loaded into Context | Source Function | Token Impact |
| --- | --- | --- | --- | --- |
| **Tier 1 (Menu)** | App startup (`build_agent`) | `=== Available Skills ===` list (`name`, `description`, `when_to_use`) | [`build_skills_prompt`](registry.py#L103-L130) | Tiny (~few tokens per skill) |
| **Tier 2 (Manual)** | Query matches a skill | Full `SKILL.md` instructions (`body`) + `--- Support Files Available ---` paths | [`load_skill`](registry.py#L136-L160) | Loaded **only** for the triggered skill |
| **Tier 3 (Extras)** | Only if instructions reference helper files | Contents of individual `scripts/`, `templates/`, or `resources/` files | [`read_file`](../agent/tools/filesystem_tools.py) | Loaded **only** when strictly needed |

---

## 10-Second Mental Model (Restaurant Menu Analogy)

> **`Scan -> Menu -> Recipe -> Extra File`**

1. **Scan (`load()`):** When opening the restaurant, organize every recipe book (`SKILL.md`) into RAM (`_skills`).
2. **Menu (`Tier 1`):** Hand the customer only a 1-line Menu Card (`name` + `description`), not the entire cookbook.
3. **Recipe (`Tier 2`):** Once an order arrives, pull only that single dish's recipe (`load_skill`) plus note where its extra boxes sit (`_list_support_files`).
4. **Extra File (`Tier 3`):** Open an extra box (`read_file`) only if that recipe explicitly asks for it.

---

## Module Responsibilities

| File | Responsibility |
| --- | --- |
| [`code_assistant/config.yaml`](../config.yaml) & [`code_assistant/config.py`](../config.py) | Defines and validates `skills.skills_dir` (defaults to `.code_assistant/skills`). |
| [`code_assistant/skills/registry.py`](registry.py) | Implements `SkillRegistry`, `SkillNotFoundError`, `_parse_skill_file()`, `_parse_yaml()`, and `_list_support_files()`. |
| [`code_assistant/skills/skill_tools.py`](skill_tools.py) | Provides singleton `get_registry()`, `reset_registry()`, `build_skills_prompt()`, and the `@tool load_skill(name)` wrapper. |
| [`code_assistant/skills/__init__.py`](__init__.py) | Exports public classes and skill tool helpers. |
| [`code_assistant/agent/factory.py`](../agent/factory.py) | Injects Tier 1 `build_skills_prompt()` into `SYSTEM_PROMPT` and registers `load_skill` in `build_agent()`. |
| [`tests/test_skills_registry.py`](../../tests/test_skills_registry.py) | Covers directory scanning, frontmatter/YAML parsing, progressive disclosure, singleton caching, and graceful error recovery. |

---

## How to Add a Skill in Any Workspace

Create a folder inside `.code_assistant/skills/` containing a `SKILL.md` file (and optional `scripts/`, `templates/`, or `resources/` directories):

```text
your-project/
└── .code_assistant/
    └── skills/
        └── python_debug/
            ├── SKILL.md                  # Required: YAML header + instructions body
            ├── scripts/
            │   └── run_debugger.py       # Optional helper script
            └── resources/
                └── common_errors.md      # Optional reference notes
```

Example `SKILL.md`:

```markdown
---
name: python_debug
description: Debug Python runtime errors and tracebacks
when_to_use: error, traceback, exception
---
1. Ask for the full traceback if it is missing.
2. Inspect the failing line with `read_file` before proposing edits.
3. Check `resources/common_errors.md` if the exception is environment-related.
```
