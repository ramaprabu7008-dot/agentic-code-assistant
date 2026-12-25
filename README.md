# Educosys Claude (`claud-project-1`)

An Agentic RAG codebase assistant powered by Tree-sitter AST parsing, vector semantic search (Qdrant / ChromaDB), and LangChain tool-calling agents (running locally with Ollama or configured cloud providers).

## Architecture

```text
educosys_claude/
├── agent/
│   ├── factory.py          # System prompt + create_agent() builder
│   ├── orchestrator.py     # Query handler invoking the compiled agent
│   └── tools.py            # @tool search_codebase semantic lookup tool
├── context/
│   ├── indexers/
│   │   ├── code_parser.py      # Tree-sitter AST + line-window chunker
│   │   ├── factory.py          # Config-driven indexer & inspector dispatch
│   │   ├── semantic_chroma.py  # Batched embeddings + ChromaDB upsert & stale pruning
│   │   └── semantic_qdrant.py  # Batched embeddings + Qdrant Docker/Cloud indexing
│   └── retrievers/
│       ├── factory.py          # Config-driven semantic retriever dispatch
│       ├── semantic_chroma.py  # Top-k semantic retrieval against ChromaDB
│       └── semantic_qdrant.py  # Top-k semantic retrieval against Qdrant
├── llm/
│   └── factory.py          # Provider factory (Ollama / OpenAI / Anthropic / HuggingFace)
├── observability/
│   └── logger.py           # Configurable logging (`EDUCOSYS_LOG_LEVEL` / `--verbose`)
├── check_services.py       # Stack health check (Ollama, ChromaDB, Qdrant, Elasticsearch, Neo4j, LangSmith)
├── config.py               # Pydantic-validated YAML config loader
├── config.yaml             # Model & store settings
└── main.py                 # CLI entrypoint & interactive REPL
```

## Prerequisites

- **Python**: `>=3.13,<4.0`
- **Poetry**: `poetry` for dependency management
- **Ollama** (default local setup):
  ```bash
  ollama pull qwen3:8b
  ollama pull nomic-embed-text
  ```
- **Docker** *(for `docker-compose.yml` Qdrant vector DB + Elasticsearch + Neo4j stack)*

## Installation & Setup

1. Clone the repository and install dependencies:
   ```bash
   poetry install
   ```
2. Copy `.env.example` to `.env` and fill in any optional keys (such as `LANGSMITH_API_KEY`):
   ```bash
   cp .env.example .env
   ```
   > Never commit `.env` or `.chromadb/` to Git — both are excluded in `.gitignore`.
3. Verify local services:
   ```bash
   poetry run check_services
   ```
4. *(Optional)* Install globally across all projects using `pipx`:
   ```bash
   pipx install -e .
   ```

## Usage

### Interactive Mode

Run inside the repo or from any other project directory (creates an isolated `.chromadb/` per workspace):

```bash
poetry run educosys_claude
# Or globally after pipx install, inside any project folder:
educosys_claude
# Or target a specific directory:
educosys_claude /path/to/another/project
```

### REPL Commands

| Command | Description |
| --- | --- |
| `/ask <question>` | Ask the agent a question about the current codebase |
| `/index [path]` | Re-index the codebase (and prune stale deleted/renamed chunks) |
| `/show_semantic_index` | Inspect indexed chunks, metadata, and embedding previews |
| `/status` | Show active workspace, LLM, embedder, and vector store index count |
| `/help` | Display available commands |
| `/exit` | Exit the assistant |

### Non-Interactive CLI Flags

```bash
educosys_claude --ask "Where is configuration loaded?"
educosys_claude --index /path/to/project
educosys_claude --verbose
educosys_claude --version
```

## Configuration

- Model providers and stores are configured in `educosys_claude/config.yaml` and validated by `educosys_claude/config.py`.
- Runtime secrets and tracing flags (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `EDUCOSYS_LOG_LEVEL`) live in `.env`.

## Development & Tests

Run the offline test suite:

```bash
poetry run pytest
```
