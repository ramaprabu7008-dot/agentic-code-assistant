# Project Build & Learning Notes (`Day 1` to `Day 8`)

> A day-by-day engineering log and revision guide documenting everything built in **Agentic Code Assistant (`code_assistant`)** — from a single-store RAG prototype to a multi-database, MCP-enabled, skill-extensible, Human-in-the-Loop coding agent.

---

## Full Architecture Overview (At a Glance)

```mermaid
flowchart TD
    User["Developer CLI / REPL (main.py)"] -->|"--ask / /ask / --auto-approve"| Orch["Agent Orchestrator (orchestrator.py)"]
    Orch <-->|"AsyncSqliteSaver STM (.memory/memory.db)"| STM["Persistent Conversation Memory"]
    Orch -->|"build_agent() + Tier 1 Skills Menu"| Agent["LangChain Tool-Calling Agent (factory.py)"]

    Agent -->|"Pause on Write/Delete/Shell (__interrupt__)"| HITL["HumanInTheLoopMiddleware -> Approve / Edit / Reject"]
    HITL -->|"Command(resume=decisions)"| Orch

    Agent -->|"Code Understanding"| RAG["Hybrid Search & Graph"]
    RAG --> Qdrant["Qdrant (Dense + Sparse BM25 RRF)"]
    RAG --> ES["Elasticsearch (Exact Symbols)"]
    RAG --> Neo4j["Neo4j (Imports & Call Graph)"]

    Agent -->|"On-Demand Tier 2/3"| Skills["Skills System (SKILL.md -> load_skill -> read_file)"]
    Agent -->|"Local Actions"| LocalTools["filesystem_tools & terminal_tools"]
    Agent -->|"External & Workspace MCP"| MCP["GitHub MCP + Filesystem MCP + Playwright MCP"]
```

---

## Day 1 (`2026-12-23`) — Foundation: Local Agentic RAG CLI & ChromaDB
**Commit:** `e195728`

### What Was Built
- Set up the Python `Poetry` project (`pyproject.toml`, `.env.example`, `.gitignore`, `docker-compose.yml`).
- Added Pydantic-validated YAML configuration ([`config.py`](code_assistant/config.py) + [`config.yaml`](code_assistant/config.yaml)).
- Built [`code_parser.py`](code_assistant/context/indexers/code_parser.py) using **Tree-sitter AST parsing** (functions, classes, methods) plus a **50-line sliding-window fallback** (10-line overlap) for non-AST/markdown files.
- Implemented semantic indexing & retrieval with **ChromaDB** (`semantic_chroma.py`) and local Ollama LLM/embeddings (`llm/factory.py`).
- Created the initial LangChain tool-calling agent (`search_codebase`), interactive CLI REPL (`/ask`, `/index`, `/show_semantic_index`, `/status`), `check_services`, and unit tests.

### Key Revision Notes
- **Why AST chunking instead of naive character splitting?** Splitting code purely by character count breaks functions in half; Tree-sitter extracts complete functions/classes with exact `start_line` and `end_line` metadata.
- **Pydantic config validation (`AppConfig`):** Fails fast at startup if `config.yaml` is invalid while `extra="allow"` still allows custom optional keys.

---

## Day 2 (`2026-12-25`) — Docker Qdrant, Multi-DB Search (ES + Neo4j), Streaming & CI
**Commits:** `e0036c6`, `f5580e0`

### What Was Built
- **Qdrant Vector Store (Docker):** Added `qdrant/qdrant` to `docker-compose.yml` (`localhost:6333`), batched semantic indexing & retrieval (`semantic_qdrant.py`), and config-driven factories (`indexers/factory.py`, `retrievers/factory.py`).
- **Lexical Search (Elasticsearch):** Built `lexical_es.py` (`search_exact`) for exact symbol names, error strings, and keywords.
- **Code Dependency Graph (Neo4j):** Built `graph_neo4j.py` (`query_code_graph`) storing `File` and `Symbol` nodes plus `DEFINES`, `IMPORTS`, and `CALLS` relationships.
- **Workspace Tools & Streaming:** Added `list_files` and `read_file` tools, live token streaming (`stream_query`), MIT license, `.pre-commit-config.yaml`, and GitHub Actions CI ([`ci.yml`](.github/workflows/ci.yml)) running Ruff + Pytest.

### Key Revision Notes
- **Why 3 databases (Tri-Store RAG)?**
  - **Qdrant (Vector / HNSW):** Understands *meaning* (even when exact words don't match).
  - **Elasticsearch (BM25 / Lexical):** Finds *exact* variable names, stack traces, and config keys.
  - **Neo4j (Graph):** Answers *structural* questions ("who calls this function?" / "what imports this file?").
- **HNSW (Hierarchical Navigable Small World):** Graph-based approximate nearest neighbor index used by Qdrant — uses multi-layer skip-list-like hops to find top-k vectors in `O(log N)` instead of scanning every point.

---

## Day 3 (`2026-12-26`) — Hybrid Search (RRF) & Persistent SQLite Short-Term Memory
**Commits:** `43fbdef`, `ffd2469`, `2532263`

### What Was Built
- **Hybrid Qdrant RAG ([`hybrid_qdrant.py`](code_assistant/context/indexers/hybrid_qdrant.py)):** Combined Dense Ollama embeddings + `FastEmbedSparse` BM25 vectors inside Qdrant using **Reciprocal Rank Fusion (RRF)** (`dense`, `sparse`, or `hybrid`).
- **Short-Term Memory ([`short_term.py`](code_assistant/memory/short_term.py)):** Added LangGraph `SqliteSaver` (`memory.db`) so conversation history persists across CLI restarts.
- **Session Management ([`session.py`](code_assistant/memory/session.py)):** Added `/new_session`, `/switch <id>`, `/session`, and `/history` commands.
- **Context Compression:** Added LangChain `SummarizationMiddleware` (`summarize_at_tokens: 4000`, `keep_last_messages: 20`) to compact old chat turns cleanly.

### Key Revision Notes
- **Hybrid Retrieval (Dense + Sparse RRF):** Ranks results by combining semantic similarity rank + keyword match rank without needing manual score normalization.
- **Checkpointing = Long-Running State:** Saving checkpoints per `thread_id` in `.memory/memory.db` lets conversations survive restarts cleanly.

---

## Day 4 (`2026-12-27`) — Agent Action Tools (`terminal_tools` & `filesystem_tools`)
**Commits:** `36616b2`, `e2b08c8`, `90dd8a5`

### What Was Built
- Refactored flat `tools.py` into a modular [`agent/tools/`](code_assistant/agent/tools/__init__.py) package:
  - [`terminal_tools.py`](code_assistant/agent/tools/terminal_tools.py): `run_command` and `run_in_directory` with timeout guards and destructive-command blocking.
  - [`filesystem_tools.py`](code_assistant/agent/tools/filesystem_tools.py): `read_file`, `write_file`, `append_file`, `delete_file`, `list_directory`, and `file_exists`.
- Wired explicit tool exports cleanly into `agent/factory.py`.

---

## Day 5 (`2026-12-28`) — Auto-Starting Local Ollama Server
**Commit:** `205a025`

### What Was Built
- Added `ensure_ollama_running()` in [`llm/factory.py`](code_assistant/llm/factory.py) to check `/api/tags`, locate `ollama.exe`, configure `OLLAMA_MODELS` / `OLLAMA_FLASH_ATTENTION` / `OLLAMA_KEEP_ALIVE`, and launch `ollama serve` detached when offline.

---

## Day 6 (`2026-12-30`) — Project Rename (`code_assistant`), GitHub MCP & Startup Diagnostics
**Commits:** `a29b91b`, `da76d33`

### What Was Built
- Renamed package and references from `educosys_claude` to `code_assistant` (`agentic-code-assistant`).
- Added MCP client scaffolding ([`mcp/config.py`](code_assistant/mcp/config.py), [`mcp/client.py`](code_assistant/mcp/client.py), [`mcp_servers.json`](code_assistant/mcp_servers.json)) with **GitHub MCP** (`@modelcontextprotocol/server-github`) and `${VAR}` env substitution.
- Upgraded `_format_runtime_error()` in [`main.py`](code_assistant/main.py) to clearly separate Docker Qdrant connection errors (`6333`), Ollama errors (`11434`), and missing models (`404`).

### Key Revision Notes
- **What is MCP (Model Context Protocol)?** A universal plug-in standard ("USB-C for AI tools") allowing an agent to talk to external tools/services (GitHub, Filesystem, Playwright browser) through standardized JSON-RPC servers without hardcoding custom API clients for every tool.

---

## Day 7 (`2027-01-01`) — Persistent Async MCP, Playwright, Qdrant Auto-Start & 3-Tier Skills
**Commit:** `fb94129`

### What Was Built
- Migrated query & session lifecycle to **async** (`open_async_checkpointer` using `AsyncSqliteSaver`, `ahandle_query`, `astream_query`) so stateful MCP servers work smoothly.
- Implemented persistent **`open_mcp_tools()`** (`AsyncExitStack` + per-server graceful fallback), added **Playwright MCP** (`@playwright/mcp@latest`), added `--no-mcp` CLI flag, and attached **`ModelCallLimitMiddleware`** (`15`) & **`ToolCallLimitMiddleware`** (`5` on browser actions) guardrails.
- Added `ensure_qdrant_running()` (`docker compose up -d qdrant`) for automatic local Qdrant startup.
- Built the **3-Tier Progressive Skills System** ([`skills/README.md`](code_assistant/skills/README.md)):
  - [`registry.py`](code_assistant/skills/registry.py): Disk scan (`load()`), YAML frontmatter + body split (`_parse_skill_file()`), Tier 1 prompt builder, and Tier 2/3 loader (`load_skill()`, `_list_support_files()`).
  - [`skill_tools.py`](code_assistant/skills/skill_tools.py): Singleton `get_registry()`, `build_skills_prompt()`, and `@tool load_skill(name)`.
  - Wired into `build_agent()` in [`factory.py`](code_assistant/agent/factory.py).

### Key Revision Notes
- **Skills Memory Formula (`Scan -> Menu -> Recipe -> Extra File`):**
  1. **Startup `load()`:** Scan `.code_assistant/skills/*/SKILL.md` into RAM (`_skills`).
  2. **Tier 1 (`build_skills_prompt`):** Inject only `name`, `description`, and `when_to_use` into `SYSTEM_PROMPT` (minimal tokens).
  3. **Tier 2 (`load_skill`):** Load the full `SKILL.md` body + support file paths *only* when a query matches.
  4. **Tier 3 (`read_file`):** Read individual `scripts/`, `templates/`, or `resources/` files *only* if the instructions ask for them.

---

## Day 8 (`2027-01-02`) — PDF Skill, Filesystem MCP, `qwen3:8b` & Human-in-the-Loop (HITL)
**Commit:** `2888d71` (+ Notes added after)

### What Was Built
- **PDF Skill ([`.code_assistant/skills/pdf/`](.code_assistant/skills/pdf/SKILL.md)):** Built a valid lowercase hyphen-safe skill package with a zero-dependency pure-Python PDF generator/inspector script (`pdf_helper.py`) and `pdf_recipes.md`.
- **Filesystem MCP:** Added `@modelcontextprotocol/server-filesystem` with dynamic `${CWD}` substitution in [`mcp/config.py`](code_assistant/mcp/config.py) (safe for Windows backslashes after `json.loads()`) and `_dedupe_tools()` in `factory.py` so MCP tools complement local `filesystem_tools` without duplicate-name schema clashes.
- **8B Local Model:** Switched default model across `config.yaml`, `.env.example`, `check_services.py`, and `README.md` to **`qwen3:8b`**.
- **Human-in-the-Loop (HITL):**
  - Configured `hitl.enabled` + `hitl.interrupt_on` (`delete_file`, `run_command`, `run_in_directory`, `write_file`, `append_file`, `edit_file`, `move_file`) in [`config.yaml`](code_assistant/config.yaml) and [`config.py`](code_assistant/config.py).
  - Attached LangChain **`HumanInTheLoopMiddleware`** in [`factory.py`](code_assistant/agent/factory.py).
  - Built interrupt detection and `Command(resume={"decisions": [...]})` loops across sync & async invoke/stream paths in [`orchestrator.py`](code_assistant/agent/orchestrator.py), with fail-closed rejection when `approval_handler=None`.
  - Built Rich interactive terminal prompts (`[y]es approve`, `[e]dit args`, `[n]o reject`) and `--auto-approve` / `-y` flag in [`main.py`](code_assistant/main.py), covered by [`test_hitl.py`](tests/test_hitl.py).
- **Claude Code UX & Core Tools:**
  - Added surgical `edit_file` (unified diff output) and line-sliced `read_file` in [`filesystem_tools.py`](code_assistant/agent/tools/filesystem_tools.py), plus disk-fast `grep_search` & `glob_files` in [`agent/tools/__init__.py`](code_assistant/agent/tools/__init__.py).
  - Added automatic workspace memory loading (`CLAUDE.md` / `AGENTS.md`) and `/init` generator in [`project_instructions.py`](code_assistant/context/project_instructions.py).
  - Upgraded CLI REPL to support natural chat directly at `>` (no `/ask` required), live `* Calling tool(...)` feedback, colored unified diffs in HITL prompts, plus `/skills` and `/tools` inspection commands.
- **Production Guardrails Layer ([`code_assistant/guardrails/`](code_assistant/guardrails/__init__.py)):**
  - Built hybrid 3-layer production defense in [`policies.py`](code_assistant/guardrails/policies.py), [`model_judge.py`](code_assistant/guardrails/model_judge.py), and [`ContentGuardrailsMiddleware`](code_assistant/guardrails/middleware.py):
    1. **Layer 1 — Deterministic Rules (~1ms):** Length bounds (`max_input_chars`), prompt-injection regex, API-key/private-key/card secret redaction, `.env`/SSH/OS path blocking, workspace boundary, and hardened cross-platform shell filter.
    2. **Layer 2 — Model-based Safety Judge (`qwen2.5:3b`):** Fast local semantic classifier (`ModelSafetyJudge`) with structured JSON verdict, LRU cache, timeout budget, and `fail_open` fallback — catches subtle disguised jailbreaks before the main `qwen3:8b` agent runs.
    3. **Layer 3 — Execution Limits & HITL:** `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, tool output secret scrubbing, and `HumanInTheLoopMiddleware` (`/guardrails` status table).

### Key Revision Notes
- **HITL Execution Flow:**
  ```text
  create_agent(..., middleware=[HumanInTheLoopMiddleware(interrupt_on=...)], checkpointer=...)
     -> agent runs -> hits gated tool -> pauses with __interrupt__ (saved in SQLite checkpoint)
     -> CLI prompts user ([y] approve / [e] edit JSON args / [n] reject)
     -> agent resumes with Command(resume={"decisions": [...]}) -> completes answer
  ```
- **Fail-Closed Safety:** Always keep default choices safe (`default="n"` in terminal UI, auto-reject when unattended unless `--auto-approve` is explicitly enabled).

---

## Quick Interview & Revision Cheat Sheet

| Concept | Problem It Solves | Where Implemented |
| --- | --- | --- |
| **Tree-sitter AST Chunking** | Prevents cutting functions mid-body during indexing | `code_assistant/context/indexers/code_parser.py` |
| **Hybrid RAG (Dense + BM25 RRF)** | Combines semantic meaning + exact symbol accuracy | `code_assistant/context/retrievers/hybrid_qdrant.py` |
| **Graph RAG (Neo4j)** | Traces cross-file imports & caller/callee chains | `code_assistant/context/retrievers/graph_neo4j.py` |
| **SQLite Checkpointer + Summarization** | Resumes sessions across restarts within token budget | `code_assistant/memory/short_term.py` |
| **MCP + Tool Deduplication** | Connects GitHub/Playwright/Filesystem cleanly | `code_assistant/mcp/client.py`, `agent/factory.py` |
| **3-Tier Skills** | Saves prompt tokens via lazy skill loading | `code_assistant/skills/registry.py`, `skill_tools.py` |
| **Human-in-the-Loop (HITL)** | Requires human approval before write/delete/shell actions | `code_assistant/agent/factory.py`, `orchestrator.py`, `main.py` |
| **Hybrid Security Guardrails** | Layer-1 rules + Layer-2 `qwen2.5:3b` semantic judge + HITL | `code_assistant/guardrails/` (`policies.py`, `model_judge.py`, `middleware.py`) |
