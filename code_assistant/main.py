from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt

# Load .env before importing package modules so env-dependent SDKs pick up settings.
load_dotenv(override=False)
_PACKAGE_ENV = Path(__file__).resolve().parent.parent / ".env"
if _PACKAGE_ENV.is_file():
    load_dotenv(dotenv_path=_PACKAGE_ENV, override=False)

from code_assistant.agent.factory import build_agent
from code_assistant.agent.orchestrator import astream_query, stream_query
from code_assistant.config import config
from code_assistant.context.indexers.factory import get_index_inspector, get_indexer
from code_assistant.context.indexers.graph_neo4j import index_codebase as index_graph
from code_assistant.context.indexers.lexical_es import index_codebase as index_lexical
from code_assistant.llm.factory import get_embedder, get_llm
from code_assistant.mcp.client import open_mcp_tools
from code_assistant.memory.session import get_current_session, new_session, switch_session
from code_assistant.memory.short_term import get_session_history, open_async_checkpointer
from code_assistant.observability.logger import configure_logging, get_logger

_DEFAULT_STREAM_QUERY = stream_query

console = Console()
logger = get_logger(__name__)


def _get_version() -> str:
    """Return installed package version."""
    try:
        return pkg_version("code-assistant")
    except PackageNotFoundError:
        return "0.1.0"


def _iter_exception_chain(exc: BaseException):
    """Yield exc and its chained causes/contexts without looping on cycles."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _format_runtime_error(exc: Exception) -> str:
    """Turn low-level connection errors into actionable hints for the user."""
    msg = str(exc)
    chain = list(_iter_exception_chain(exc))
    combined_text = " ".join(str(err).lower() for err in chain)
    modules = " ".join(getattr(type(err), "__module__", "").lower() for err in chain)
    type_names = " ".join(type(err).__name__.lower() for err in chain)

    if "6333" in combined_text or "qdrant" in combined_text or "qdrant_client" in modules:
        qdrant_url = (
            os.getenv("QDRANT_URL", "").strip()
            or config.get("qdrant", {}).get("url")
            or "http://localhost:6333"
        )
        return (
            f"{msg} — check that Docker Qdrant is running at {qdrant_url} "
            "(open Docker Desktop & run: docker compose up -d qdrant)."
        )

    if "not found" in combined_text and ("model" in combined_text or "404" in combined_text):
        return (
            f"{msg} — run 'ollama pull {config['llm']['model']}' "
            "or verify your OLLAMA_MODELS directory."
        )

    is_connection_err = (
        "connect" in type_names
        or "refused" in combined_text
        or "10061" in combined_text
        or "11434" in combined_text
    )
    if "11434" in combined_text or "ollama" in combined_text or (is_connection_err and "openai" in modules):
        return (
            f"{msg} — check that your configured model provider "
            f"({config['llm']['provider']} / {config['embeddings']['provider']}) is running."
        )
    if is_connection_err:
        return (
            f"{msg} — a local backend service may be offline; run 'check_services' "
            "and verify Ollama and Docker services are running."
        )
    return msg


def _get_index_count(index) -> int | None:
    """Return total stored chunks across ChromaDB, QdrantVectorStore, or test doubles."""
    if hasattr(index, "count") and callable(index.count):
        return int(index.count())
    client = getattr(index, "client", None)
    if client is not None and hasattr(client, "get_collection"):
        collection_name = getattr(index, "collection_name", None) or config["qdrant"]["collection_name"]
        try:
            info = client.get_collection(collection_name)
            return int(info.points_count or 0)
        except Exception:
            return None
    return None


def _sync_secondary_indexes(repo_path: str, *, force: bool = False) -> None:
    """Best-effort sync of Elasticsearch lexical index and Neo4j code graph."""
    try:
        es_count = index_lexical(repo_path, force=force)
        logger.info("Elasticsearch index synced (%d chunks)", es_count)
    except Exception as exc:
        logger.warning("Skipping Elasticsearch sync (service offline or unavailable): %s", exc)

    try:
        graph_counts = index_graph(repo_path, force=force)
        logger.info("Neo4j code graph synced (%s)", graph_counts)
    except Exception as exc:
        logger.warning("Skipping Neo4j sync (service offline or unavailable): %s", exc)


def get_or_create_index():
    """Load existing vector store index or index the current working directory."""
    repo_path = str(Path.cwd())
    logger.info("Checking index for: %s", repo_path)
    console.print(f"[dim]Checking index for {repo_path}...[/dim]")
    index = get_indexer()(repo_path)
    _sync_secondary_indexes(repo_path, force=False)
    return index


def show_semantic_index(index) -> None:
    """Display stored chunks, metadata, and embedding vector previews."""
    total = _get_index_count(index)
    if total == 0:
        console.print("[yellow]Semantic index is empty. Run '/index <path>' first.[/yellow]")
        return
    get_index_inspector()(index)


def initialize():
    """Bootstrap LLM, embedder, index, and session before the REPL starts."""
    llm = get_llm()
    embedder = get_embedder()
    console.print(f"[dim]LLM: {config['llm']['provider']} / {config['llm']['model']}[/dim]")
    console.print(
        f"[dim]Embedder: {config['embeddings']['provider']} / {config['embeddings']['model']}[/dim]"
    )
    mode_info = (
        f" ({config['vector_store'].get('retrieval_mode', 'hybrid')})"
        if config["vector_store"]["provider"] == "qdrant"
        else ""
    )
    console.print(f"[dim]Vector Store: {config['vector_store']['provider']}{mode_info}[/dim]")

    index = get_or_create_index()
    session_id = get_current_session()
    console.print(f"[dim]Session: {session_id}[/dim]")
    count = _get_index_count(index)
    suffix = f" - {count} chunks indexed" if count is not None else ""
    console.print(f"[green]✓ Ready{suffix}[/green]\n")
    return llm, embedder, index, session_id


def _print_help() -> None:
    console.print("[yellow]Available commands:[/yellow]")
    console.print("  [bold]/ask <question>[/bold]        - ask a question about the codebase")
    console.print("  [bold]/index [path][/bold]          - index or re-index vector, lexical & graph stores")
    console.print("  [bold]/show_index[/bold]            - show all chunks in the semantic/hybrid index")
    console.print("  [bold]/new_session[/bold]           - start a fresh conversation session")
    console.print("  [bold]/switch <session_id>[/bold]   - resume a past conversation session")
    console.print("  [bold]/session[/bold]               - show current session ID")
    console.print("  [bold]/history[/bold]               - show messages saved in current session")
    console.print("  [bold]/status[/bold]                - show current workspace, models, and index count")
    console.print("  [bold]/help[/bold]                  - show this command list")
    console.print("  [bold]/exit[/bold]                  - quit the assistant")


def _print_status(index, thread_id: str = "default") -> None:
    provider = str(config.get("vector_store", {}).get("provider", "chromadb")).strip().lower()
    count = _get_index_count(index)
    count_label = f"{count} chunks" if count is not None else "unknown count"
    console.print(f"  [bold]Workspace:[/bold] {Path.cwd()}")
    console.print(f"  [bold]Session:[/bold]   {thread_id}")
    console.print(f"  [bold]LLM:[/bold]       {config['llm']['provider']} / {config['llm']['model']}")
    console.print(
        f"  [bold]Embedder:[/bold]  {config['embeddings']['provider']} / {config['embeddings']['model']}"
    )
    if provider == "qdrant":
        mode = str(config.get("vector_store", {}).get("retrieval_mode", "hybrid")).strip().lower()
        console.print(
            f"  [bold]Qdrant:[/bold]    {config['qdrant']['collection_name']} ({mode}, {count_label})"
        )
    else:
        console.print(
            f"  [bold]ChromaDB:[/bold]  {config['chromadb']['collection_name']} ({count_label})"
        )


def _apply_target_directory(target_arg: str | None) -> bool:
    """Switch cwd to target_arg if provided so .chromadb and tools target that project."""
    if not target_arg or not target_arg.strip():
        return True

    target_path = Path(target_arg).expanduser().resolve()
    if not target_path.is_dir():
        console.print(f"[red]Directory not found: {target_path}[/red]")
        return False

    os.chdir(target_path)
    target_env = target_path / ".env"
    if target_env.is_file():
        load_dotenv(dotenv_path=target_env, override=True)
        if _PACKAGE_ENV.is_file():
            load_dotenv(dotenv_path=_PACKAGE_ENV, override=False)
    return True


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="code_assistant",
        description="RAG-powered codebase assistant",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Target project directory (defaults to current working directory)",
    )
    parser.add_argument(
        "-q",
        "--ask",
        dest="question",
        default=None,
        help="Run a single question non-interactively and exit",
    )
    parser.add_argument(
        "--index",
        dest="index_target",
        nargs="?",
        const=".",
        default=None,
        help="Index the target codebase path and exit",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Skip external MCP servers for faster local-only tool execution",
    )
    parser.add_argument(
        "-y",
        "--auto-approve",
        action="store_true",
        help="Skip interactive human-in-the-loop prompts for file-write and shell tools",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"code_assistant {_get_version()}",
    )
    return parser


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True when fn accepts keyword argument name (explicitly or via **kwargs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _prompt_edited_args(original_args: dict[str, Any]) -> dict[str, Any] | None:
    """Ask the user for replacement JSON arguments; return None if cancelled."""
    console.print("[dim]Enter updated JSON arguments (or leave blank to cancel):[/dim]")
    while True:
        raw = Prompt.ask("Edited JSON", default=json.dumps(original_args)).strip()
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            console.print(f"[red]Invalid JSON: {exc}. Try again.[/red]")
            continue
        if not isinstance(parsed, dict):
            console.print("[red]Arguments must be a JSON object (e.g. {\"key\": \"value\"}).[/red]")
            continue
        return parsed


def _prompt_hitl_approval(hitl_request: dict[str, Any]) -> list[dict[str, Any]]:
    """Interactive terminal prompt letting the user approve, edit, or reject pending tool calls."""
    action_requests = hitl_request.get("action_requests", [])
    review_configs = hitl_request.get("review_configs", [])
    decisions: list[dict[str, Any]] = []
    total = len(action_requests)

    console.print()
    for idx, action in enumerate(action_requests):
        tool_name = str(action.get("name", "unknown"))
        tool_args = action.get("args", {})
        allowed = (
            review_configs[idx].get("allowed_decisions", ["approve", "edit", "reject"])
            if idx < len(review_configs)
            else ["approve", "edit", "reject"]
        )
        formatted_args = escape(json.dumps(tool_args, indent=2, default=str))
        header = f"Human Approval Required ({idx + 1}/{total})" if total > 1 else "Human Approval Required"
        console.print(
            Panel.fit(
                f"[bold yellow]Tool:[/bold yellow] [bold]{escape(tool_name)}[/bold]\n"
                f"[bold yellow]Args:[/bold yellow]\n{formatted_args}",
                title=f"[bold red]{header}[/bold red]",
                border_style="yellow",
            )
        )

        choices = ["y"]
        labels = ["[y]es approve"]
        if "edit" in allowed:
            choices.append("e")
            labels.append("[e]dit args")
        choices.append("n")
        labels.append("[n]o reject")

        choice = Prompt.ask(
            f"Action ({', '.join(labels)})",
            choices=choices,
            default="n",
        ).strip().lower()

        if choice == "y":
            decisions.append({"type": "approve"})
        elif choice == "e" and "edit" in allowed:
            edited_args = _prompt_edited_args(tool_args if isinstance(tool_args, dict) else {})
            if edited_args is None:
                decisions.append({"type": "reject", "message": "User cancelled tool argument edit."})
            else:
                decisions.append({"type": "edit", "edited_action": {"name": tool_name, "args": edited_args}})
        else:
            reason = Prompt.ask("Rejection reason (optional)", default="").strip()
            decision: dict[str, Any] = {"type": "reject"}
            if reason:
                decision["message"] = reason
            decisions.append(decision)

    console.print("[dim]Resuming agent...[/dim]\n")
    return decisions


async def _execute_ask(
    question: str,
    agent,
    thread_id: str = "default",
    *,
    approval_handler: Any = None,
) -> None:
    logger.info("Ask command received: %s", question)
    console.print(f"[dim]Searching for: {question}...[/dim]\n")
    try:
        has_output = False
        if stream_query is not _DEFAULT_STREAM_QUERY:
            for token in stream_query(question, thread_id=thread_id, agent=agent):
                console.print(token, end="", markup=False, highlight=False)
                sys.stdout.flush()
                has_output = True
        else:
            stream_kwargs: dict[str, Any] = {}
            if approval_handler is not None and _accepts_kwarg(astream_query, "approval_handler"):
                stream_kwargs["approval_handler"] = approval_handler
            async for token in astream_query(question, thread_id=thread_id, agent=agent, **stream_kwargs):
                console.print(token, end="", markup=False, highlight=False)
                sys.stdout.flush()
                has_output = True
        if has_output:
            console.print("\n")
        else:
            console.print("[yellow]No response generated.[/yellow]\n")
    except Exception as exc:
        logger.error("Query failed: %s", exc)
        console.print(f"\n[red]Query error: {_format_runtime_error(exc)}[/red]")


async def _run_session(args: argparse.Namespace, llm: Any, index: Any, session_id: str) -> int:
    """Build the async agent with persistent SQLite STM & MCP sessions and serve --ask or REPL."""
    needs_checkpointer = _accepts_kwarg(build_agent, "checkpointer")
    accepts_include_mcp = _accepts_kwarg(build_agent, "include_mcp")
    accepts_mcp_tools = _accepts_kwarg(build_agent, "mcp_tools")
    accepts_use_hitl = _accepts_kwarg(build_agent, "use_hitl")
    use_mcp = not getattr(args, "no_mcp", False)
    auto_approve = bool(getattr(args, "auto_approve", False))
    approval_handler = None if auto_approve else _prompt_hitl_approval

    checkpointer_ctx = open_async_checkpointer() if needs_checkpointer else nullcontext(None)
    mcp_ctx = open_mcp_tools() if (use_mcp and accepts_mcp_tools) else nullcontext(None)

    async with checkpointer_ctx as checkpointer, mcp_ctx as session_mcp_tools:
        try:
            build_kwargs: dict[str, Any] = {}
            if needs_checkpointer:
                build_kwargs["checkpointer"] = checkpointer
            if accepts_include_mcp:
                build_kwargs["include_mcp"] = use_mcp
            if accepts_mcp_tools and session_mcp_tools is not None:
                build_kwargs["mcp_tools"] = session_mcp_tools
            if accepts_use_hitl and auto_approve:
                build_kwargs["use_hitl"] = False
            maybe_agent = build_agent(llm, **build_kwargs)
            agent = await maybe_agent if inspect.isawaitable(maybe_agent) else maybe_agent
        except Exception as exc:
            logger.error("Initialization failed: %s", exc)
            console.print(f"[red]Startup error: {_format_runtime_error(exc)}[/red]")
            return 1

        if args.question is not None:
            cleaned_question = args.question.strip()
            if not cleaned_question:
                console.print("[yellow]Please provide a non-empty question with --ask.[/yellow]")
                return 1
            await _execute_ask(cleaned_question, agent, thread_id=session_id, approval_handler=approval_handler)
            return 0

        console.print("Type [bold]'/help'[/bold] for commands or [bold]'/exit'[/bold] to quit\n")

        while True:
            try:
                user_input = Prompt.ask("[bold green]>[/bold green]").strip()
            except (KeyboardInterrupt, EOFError):
                logger.info("Shutting down on interrupt")
                console.print("\n[dim]Goodbye![/dim]")
                break

            if not user_input:
                continue

            lowered = user_input.lower()
            if lowered in ("/exit", "/quit"):
                logger.info("Shutting down")
                console.print("[dim]Goodbye![/dim]")
                break

            if lowered in ("/help", "help", "/?"):
                _print_help()

            elif lowered == "/status":
                _print_status(index, thread_id=session_id)

            elif lowered in ("/new_session", "/clear", "/new"):
                session_id = new_session()
                console.print(f"[green]New session started: {session_id}[/green]")

            elif lowered == "/switch" or lowered.startswith("/switch "):
                target = user_input[7:].strip()
                if not target:
                    console.print("[yellow]Please provide a session ID after /switch.[/yellow]")
                    continue
                session_id = switch_session(target)
                console.print(f"[green]Switched to session: {session_id}[/green]")

            elif lowered == "/session":
                console.print(f"[dim]Current session: {session_id}[/dim]")

            elif lowered == "/history":
                history = get_session_history(session_id)
                if not history:
                    console.print("[yellow]No messages saved in this session yet.[/yellow]")
                else:
                    console.print(f"\n[bold]Session History ({len(history)} messages)[/bold]")
                    for item in history:
                        role_color = "green" if item["role"] == "user" else "cyan"
                        preview = escape(str(item["content"])[:250])
                        console.print(f"  [{role_color}]{item['role']}[/{role_color}]: {preview}")
                    console.print()

            elif lowered == "/ask" or lowered.startswith("/ask "):
                question = user_input[4:].strip()
                if not question:
                    console.print("[yellow]Please provide a question after /ask.[/yellow]")
                    continue
                await _execute_ask(question, agent, thread_id=session_id, approval_handler=approval_handler)

            elif lowered in ("/show_semantic_index", "/show_index"):
                logger.info("Showing semantic index")
                show_semantic_index(index)

            elif lowered == "/index" or lowered.startswith("/index "):
                target = user_input[6:].strip() or str(Path.cwd())
                target_path = Path(target).expanduser().resolve()
                if not target_path.is_dir():
                    console.print(f"[red]Directory not found: {target_path}[/red]")
                    continue

                if Path.cwd() not in (target_path, *target_path.parents):
                    os.chdir(target_path)

                logger.info("Index command received: %s", target_path)
                console.print(f"[dim]Indexing codebase at '{target_path}'...[/dim]")
                try:
                    index = get_indexer()(str(target_path), force=True)
                    _sync_secondary_indexes(str(target_path), force=True)
                    count = _get_index_count(index)
                    suffix = f" - {count} chunks indexed" if count is not None else ""
                    console.print(f"[green]✓ Ready{suffix}[/green]")
                except Exception as exc:
                    logger.error("Indexing failed: %s", exc)
                    console.print(f"[red]Indexing error: {_format_runtime_error(exc)}[/red]")

            else:
                logger.warning("Unknown command received: %s", user_input)
                console.print("[yellow]Unknown command.[/yellow]")
                _print_help()

    return 0


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for Code Assistant."""
    args = _build_arg_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)

    raw_target = args.path
    if args.index_target is not None and args.index_target != ".":
        raw_target = args.index_target

    if not _apply_target_directory(raw_target):
        return 1

    logger.info("Starting Code Assistant in %s", Path.cwd())
    console.print("\n[bold blue]Code Assistant[/bold blue] - RAG-powered code assistant")
    console.print(f"[dim]Workspace: {Path.cwd()}[/dim]")

    if args.index_target is not None:
        try:
            index = get_indexer()(str(Path.cwd()), force=True)
            _sync_secondary_indexes(str(Path.cwd()), force=True)
            count = _get_index_count(index)
            suffix = f" - {count} chunks indexed" if count is not None else ""
            console.print(f"[green]✓ Ready{suffix}[/green]")
            return 0
        except Exception as exc:
            logger.error("Indexing failed: %s", exc)
            console.print(f"[red]Indexing error: {_format_runtime_error(exc)}[/red]")
            return 1

    try:
        init_result = initialize()
        if len(init_result) == 4:
            llm, _embedder, index, session_id = init_result
        else:
            llm, _embedder, index = init_result
            session_id = get_current_session()
    except Exception as exc:
        logger.error("Initialization failed: %s", exc)
        console.print(f"[red]Startup error: {_format_runtime_error(exc)}[/red]")
        return 1

    return asyncio.run(_run_session(args, llm, index, session_id))


if __name__ == "__main__":
    raise SystemExit(run())
