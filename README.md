# Agentic Code Assistant (`code_assistant`)

[![CI](https://github.com/ramaprabu7008-dot/agentic-code-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ramaprabu7008-dot/agentic-code-assistant/actions/workflows/ci.yml)
![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)
![Linted with Ruff](https://img.shields.io/badge/linter-ruff-purple.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

A local, privacy-first **Agentic RAG codebase assistant** CLI built with Python, Tree-sitter AST parsing, LangChain tool-calling agents (with conversation memory and token streaming), Ollama, Qdrant / ChromaDB, Elasticsearch, and Neo4j.

## How It Works

```mermaid
flowchart LR
    Repo["Target Codebase"] --> Parser["Tree-sitter AST + Python AST Parser"]
    Parser --> Qdrant["Semantic Vector DB (Qdrant / ChromaDB)"]
    Parser --> ES["Lexical Search (Elasticsearch)"]
    Parser --> Neo4j["Code Dependency Graph (Neo4j)"]

    User["Developer Question (/ask)"] --> Agent["LangChain Agent + SqliteSaver STM"]
    Agent --> Qdrant
    Agent --> ES
    Agent --> Neo4j
    Agent --> Tools["Workspace Tools (list_files / read_file)"]
    Agent --> Stream["Streamed Answer (Ollama qwen3:8b / OpenAI / Anthropic)"]
```

## Features

- **Multi-language AST Parsing:** Extracts functions, classes, methods, and sliding-window text chunks via `tree-sitter`.
- **Configurable Vector & Hybrid Search:** Switch cleanly between **Qdrant** (`hybrid` Dense + `FastEmbedSparse` BM25 RRF, `dense`, or `sparse`) and **ChromaDB** via `config.yaml`.
- **Hybrid Retrieval & Code Graph Tools:**
  - `search_codebase`: Semantic vector search (`Qdrant` / `ChromaDB`).
  - `search_exact`: Fast keyword/symbol search (`Elasticsearch`).
  - `query_code_graph`: Imports, symbol definitions, and function call relationships (`Neo4j`).
  - `list_files` / `glob_files` / `grep_search` / `read_file` / `edit_file` / `filesystem_tools`: Fast workspace globbing, regex search, line-sliced reads, surgical diff edits (`edit_file`), plus `write_file`, `append_file`, `delete_file`, `list_directory`, and `file_exists`.
  - **Workspace Memory (`CLAUDE.md` / `/init`):** Automatically loads `CLAUDE.md` / `AGENTS.md` project instructions at startup (generate one with `/init`).
  - **Interactive Claude Code UX:** Chat naturally at `>` without `/ask`, see live `Calling tool(...)` indicators, inspect `/skills` & `/tools`, and review colored diff previews before HITL edits.
  - **Progressive Skills System ([Architecture Docs](code_assistant/skills/README.md)):** 3-tier lazy-loading skill catalog (`.code_assistant/skills/*/SKILL.md`) via `SkillRegistry` & `load_skill` so full instructions load only on demand.
  - `run_command` / `run_in_directory`: Timeout-protected shell execution with destructive command blocking.
  - **Human-in-the-Loop (HITL) Approval:** High-impact actions (`delete_file`, `run_command`, `run_in_directory`, `write_file`, `append_file`, `edit_file`, `move_file`) pause cleanly via LangChain `HumanInTheLoopMiddleware` so you can **approve**, **edit arguments**, or **reject** before execution (pass `--auto-approve` / `-y` for unattended runs).
  - **Production Security & Reliability Guardrails (`guardrails/`):** Hybrid 3-layer defense — Layer 1 fast deterministic rules (prompt-injection filter, secret/API-key/PII redaction, `.env`/SSH/system path shielding, workspace boundary, cross-platform shell filter), Layer 2 local **Model-based Safety Judge** (`qwen2.5:3b` semantic classification with LRU cache & fail-open toggle), and Layer 3 call-limit middleware & HITL approvals (`/guardrails`).
  - **Build & Revision Log:** Full Day 1 to Day 8 architecture & study notes documented in [`LEARNING_NOTES.md`](LEARNING_NOTES.md).
  - **MCP Integrations & Guardrails:** Connects to **GitHub MCP** (`@modelcontextprotocol/server-github`), **Filesystem MCP** (`@modelcontextprotocol/server-filesystem`), and **Playwright Browser MCP** (`@playwright/mcp@latest`) via persistent stdio sessions in `mcp_servers.json`, protected by `ModelCallLimitMiddleware` & `ToolCallLimitMiddleware`.
- **Interactive CLI & Persistent Memory:** Install with `pipx` and run inside *any* project folder with live token streaming and persistent SQLite short-term memory across restarts (`/new_session`, `/switch`, `/session`).
- **Observability:** Structured logging (`--verbose` / `CODE_ASSISTANT_LOG_LEVEL`) and optional **LangSmith** tracing.

## Project Structure

```text
code_assistant/
├── agent/
│   ├── factory.py              # Tool-calling agent builder + SQLite checkpointer
│   ├── orchestrator.py         # Query execution & live token streaming
│   └── tools/
│       ├── __init__.py         # search_codebase, grep_search, glob_files, search_exact, query_code_graph, list_files
│       ├── filesystem_tools.py # read_file (with line ranges), edit_file (diff), write/append/delete/list/exists
│       └── terminal_tools.py   # run_command & run_in_directory shell tools with safety guardrails
├── mcp/
│   ├── config.py               # JSON loader with ${VAR} & dynamic ${CWD} substitution
│   └── client.py               # Async MultiServerMCPClient & persistent session manager
├── memory/
│   ├── session.py              # Persistent session ID tracking (get/new/switch)
│   └── short_term.py           # LangGraph SqliteSaver + SummarizationMiddleware STM
├── context/
│   ├── project_instructions.py # Auto-loads CLAUDE.md / AGENTS.md & generates /init template
│   ├── indexers/
│   │   ├── code_parser.py      # Tree-sitter AST + line-window chunker
│   │   ├── factory.py          # Config-driven vector indexer & inspector dispatch
│   │   ├── semantic_qdrant.py  # Batched dense embeddings + Qdrant Docker/Cloud indexing
│   │   ├── hybrid_qdrant.py    # Dense + FastEmbedSparse (BM25) hybrid Qdrant indexing
│   │   ├── semantic_chroma.py  # Batched embeddings + ChromaDB upsert & stale pruning
│   │   ├── lexical_es.py       # Elasticsearch keyword indexer
│   │   └── graph_neo4j.py      # Neo4j File/Symbol/IMPORTS/CALLS graph indexer
│   └── retrievers/
│       ├── factory.py          # Config-driven semantic/hybrid retriever dispatch
│       ├── semantic_qdrant.py  # Top-k dense vector search against Qdrant
│       ├── hybrid_qdrant.py    # Dense + Sparse BM25 RRF hybrid search in Qdrant
│       ├── semantic_chroma.py  # Top-k vector search against ChromaDB
│       ├── lexical_es.py       # Ranked multi-match lookup in Elasticsearch
│       └── graph_neo4j.py      # Cypher relation queries in Neo4j
├── llm/
│   └── factory.py              # LLM & embedding provider factory + auto-start local Ollama server
├── guardrails/
│   ├── __init__.py             # Public exports for guardrail policies, judge & middleware
│   ├── policies.py             # Layer-1 deterministic injection, secret, path & shell rules
│   ├── model_judge.py          # Layer-2 ModelSafetyJudge classifier (local qwen2.5:3b + cache)
│   └── middleware.py           # Hybrid ContentGuardrailsMiddleware (before_model, wrap_tool_call, after_agent)
├── observability/
│   └── logger.py               # Configurable logging
├── skills/
│   ├── __init__.py             # Public exports for skills registry & tools
│   ├── registry.py             # 3-tier SKILL.md parser, catalog & support file discovery
│   ├── skill_tools.py          # Singleton registry accessor & @tool load_skill
│   └── README.md               # Skills 3-tier architecture diagram & guide
├── check_services.py           # Rich stack health check (Ollama, ChromaDB, Qdrant, ES, Neo4j, LangSmith)
├── config.py                   # Pydantic-validated YAML config loader
├── config.yaml                 # Model & datastore configuration
├── mcp_servers.json            # MCP server definitions (GitHub, Filesystem & Playwright MCP via npx stdio)
└── main.py                     # CLI entrypoint & interactive REPL
```

## Prerequisites

- **Python**: `>=3.13,<4.0`
- **Poetry**: dependency management (`poetry`)
- **Docker**: runs **Qdrant**, **Elasticsearch**, and **Neo4j** locally via `docker-compose.yml`
- **Node.js (`npx`)** *(optional, for GitHub MCP)*: runs `@modelcontextprotocol/server-github` configured in `code_assistant/mcp_servers.json`
- **Ollama** (default local models):
  ```bash
  ollama pull qwen3:8b
  ollama pull nomic-embed-text
  ```

## Installation & Setup

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/ramaprabu7008-dot/agentic-code-assistant.git
   cd agentic-code-assistant
   poetry install
   ```
2. Start local Docker services (Qdrant + Elasticsearch + Neo4j):
   ```bash
   docker compose up -d
   ```
      > Qdrant Dashboard UI is available locally at `http://localhost:6333/dashboard`.
   >
   > `code_assistant` runs on `qwen3:8b` (`num_ctx: 8192`, `keep_alive: 15m`) by default for stronger local reasoning and tool calling. Pass `--no-mcp` when running purely local codebase queries for faster execution.
3. Create `.env` from `.env.example` (never commit `.env` to Git), and optionally set `GITHUB_TOKEN` to enable GitHub MCP tools:
   ```bash
   cp .env.example .env
   ```
4. Verify all services:
   ```bash
   poetry run check_services
   ```
5. *(Optional)* Install globally across all repositories using `pipx`:
   ```bash
   pipx install -e .
   ```

## Usage

### Interactive REPL

```bash
poetry run code_assistant
# Or target any external repository:
code_assistant /path/to/another/project
```

| Command | Description |
| --- | --- |
| `<question>` | Ask or instruct the agent directly (no `/ask` prefix required) |
| `/ask <question>` | Explicit alias to ask a question about the codebase |
| `/init [--force]` | Generate a starter `CLAUDE.md` project guide in the active workspace |
| `/skills` | List discovered workspace skills (`.code_assistant/skills/`) |
| `/tools` | Show all registered local + MCP tools and `[HITL]` / `[AUTO]` status |
| `/guardrails` | Display active input, secret redaction, path, shell, and call-limit policies |
| `/index [path]` | Re-index semantic (Qdrant/Chroma), lexical (ES), and graph (Neo4j) stores |
| `/show_index` | Inspect stored chunks, metadata, and previews (`/show_semantic_index` alias) |
| `/status` | Show active workspace, session ID, models, and indexed chunk count |
| `/new_session` | Start a fresh persistent conversation session |
| `/switch <session_id>` | Resume a previous conversation session by ID |
| `/session` | Print the active conversation session ID |
| `/history` | View saved conversation messages for the current session |
| `/help` | List all interactive commands |
| `/exit` | Quit the assistant |

### Non-Interactive CLI Flags

```bash
code_assistant --index .
code_assistant --ask "How does get_indexer choose between Qdrant and ChromaDB?"
code_assistant --verbose
code_assistant --auto-approve --ask "Create summary notes"
code_assistant --version
```

## Development & Tests

Run linting and the offline unit test suite:

```bash
poetry run ruff check code_assistant tests
poetry run pytest -v
```
