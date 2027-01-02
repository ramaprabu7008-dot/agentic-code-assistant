from __future__ import annotations

import argparse
import asyncio
import difflib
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
from rich.table import Table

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
from code_assistant.context.project_instructions import (
    generate_project_instructions,
    load_project_instructions,
)
from code_assistant.llm.factory import get_embedder, get_llm
from code_assistant.mcp.client import open_mcp_tools
from code_assistant.memory.session import get_current_session, new_session, switch_session
from code_assistant.memory.short_term import get_session_history, open_async_checkpointer
from code_assistant.observability.logger import configure_logging, get_logger
from code_assistant.skills.skill_tools import get_registry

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
    console.print("  [bold]<question>[/bold]             - ask anything directly (no /ask needed)")
    console.print("  [bold]/ask <question>[/bold]        - explicit alias to ask about the codebase")
    console.print("  [bold]/init [--force][/bold]        - generate a starter CLAUDE.md project guide")
    console.print("  [bold]/skills[/bold]                - list discovered workspace skills")
    console.print("  [bold]/tools[/bold]                 - list active tools and HITL approval gates")
    console.print("  [bold]/guardrails[/bold]            - show active input, path, shell, and output safety policies")
    console.print("  [bold]/index [path][/bold]          - index or re-index vector, lexical & graph stores")
    console.print("  [bold]/show_index[/bold]            - show all chunks in the semantic/hybrid index")
    console.print("  [bold]/new_session[/bold]           - start a fresh conversation session")
    console.print("  [bold]/switch <session_id>[/bold]   - resume a past conversation session")
    console.print("  [bold]/session[/bold]               - show current session ID")
    console.print("  [bold]/history[/bold]               - show messages saved in current session")
    console.print("  [bold]/status[/bold]                - show workspace, models, skills, and HITL status")
    console.print("  [bold]/help[/bold]                  - show this command list")
    console.print("  [bold]/exit[/bold]                  - quit the assistant")


def _print_skills() -> None:
    registry = get_registry()
    names = registry.skill_names
    if not names:
        skills_dir = config.get("skills", {}).get("skills_dir", ".code_assistant/skills")
        console.print(f"[yellow]No skills loaded (expected under '{skills_dir}/<name>/SKILL.md').[/yellow]")
        return

    table = Table(title="Loaded Skills", show_lines=False)
    table.add_column("Name", style="bold cyan")
    table.add_column("Description")
    table.add_column("When To Use", style="dim")
    for name in names:
        meta = registry._skills[name].get("meta", {})
        table.add_row(
            escape(name),
            escape(str(meta.get("description", ""))),
            escape(str(meta.get("when_to_use", ""))),
        )
    console.print(table)


def _print_tools(agent: Any, *, auto_approve: bool = False) -> None:
    tools_node = getattr(agent, "nodes", {}).get("tools") if hasattr(agent, "nodes") else None
    bound = getattr(tools_node, "bound", None) if tools_node is not None else None
    tools_by_name = getattr(bound, "_tools_by_name", None)
    if not isinstance(tools_by_name, dict) or not tools_by_name:
        console.print("[yellow]Tool inspection is unavailable for this agent.[/yellow]")
        return

    hitl_cfg = config.get("hitl", {})
    gated = set(hitl_cfg.get("interrupt_on", [])) if (hitl_cfg.get("enabled", True) and not auto_approve) else set()

    table = Table(title=f"Registered Tools ({len(tools_by_name)})", show_lines=False)
    table.add_column("Tool", style="bold")
    table.add_column("Approval")
    table.add_column("Description", style="dim")
    for name in sorted(tools_by_name):
        tool_obj = tools_by_name[name]
        badge = "[yellow]HITL[/yellow]" if name in gated else "[green]AUTO[/green]"
        desc = str(getattr(tool_obj, "description", "")).splitlines()[0][:80]
        table.add_row(escape(name), badge, escape(desc))
    console.print(table)


def _print_guardrails(*, auto_approve: bool = False) -> None:
    cfg = config.get("guardrails", {})
    if not isinstance(cfg, dict):
        cfg = {}
    enabled = bool(cfg.get("enabled", True))
    hitl_enabled = bool(config.get("hitl", {}).get("enabled", True)) and not auto_approve

    def _badge(flag: bool) -> str:
        return "[green]ON[/green]" if (enabled and flag) else "[red]OFF[/red]"

    table = Table(title="Active Security & Reliability Guardrails", show_lines=False)
    table.add_column("Layer", style="bold cyan")
    table.add_column("Status")
    table.add_column("Policy Details", style="dim")
    table.add_row(
        "Input Prompt Filter",
        _badge(bool(cfg.get("block_prompt_injection", True))),
        f"Blocks injection/exfiltration & limits input to {cfg.get('max_input_chars', 16000)} chars",
    )
    mb_cfg = cfg.get("model_based", {}) if isinstance(cfg.get("model_based"), dict) else {}
    mb_on = bool(mb_cfg.get("enabled", True))
    table.add_row(
        "Model Safety Judge",
        _badge(mb_on),
        f"{mb_cfg.get('provider', 'ollama')} / {mb_cfg.get('model', 'qwen2.5:3b')} "
        f"(fail_open={mb_cfg.get('fail_open', True)})",
    )
    table.add_row(
        "Secret & PII Redaction",
        _badge(bool(cfg.get("redact_secrets", True))),
        "Masks API keys, private keys, bearer tokens, env secrets, and Luhn cards",
    )
    table.add_row(
        "Sensitive Path Shield",
        _badge(bool(cfg.get("protect_sensitive_paths", True))),
        "Blocks .env, SSH keys, .pem/.key, .git/config, and OS system folders",
    )
    table.add_row(
        "Workspace Boundary",
        _badge(bool(cfg.get("restrict_workspace", True))),
        "Restricts agent file tools to active workspace, skills dir, and temp dir",
    )
    table.add_row(
        "Hardened Shell Filter",
        "[green]ON[/green]",
        "Blocks destructive wipes, pipe-to-shell scripts, and .env shell exfiltration",
    )
    table.add_row(
        "Call-Limit Guardrails",
        "[green]ON[/green]",
        f"Model limit={cfg.get('model_call_limit', 15)}, Browser limit={cfg.get('browser_tool_limit', 5)}",
    )
    table.add_row(
        "Human-in-the-Loop",
        "[green]ON[/green]" if hitl_enabled else "[yellow]AUTO-APPROVE[/yellow]",
        "Pauses on file writes, edits, deletes, and shell commands",
    )
    console.print(table)


def _print_status(index, thread_id: str = "default", *, auto_approve: bool = False) -> None:
    provider = str(config.get("vector_store", {}).get("provider", "chromadb")).strip().lower()
    count = _get_index_count(index)
    count_label = f"{count} chunks" if count is not None else "unknown count"
    has_instructions = bool(load_project_instructions())
    skill_count = len(get_registry().skill_names)
    hitl_enabled = bool(config.get("hitl", {}).get("enabled", True)) and not auto_approve
    guardrails_enabled = bool(config.get("guardrails", {}).get("enabled", True))
    console.print(f"  [bold]Workspace:[/bold]  {Path.cwd()}")
    console.print(f"  [bold]Session:[/bold]    {thread_id}")
    console.print(f"  [bold]LLM:[/bold]        {config['llm']['provider']} / {config['llm']['model']}")
    console.print(
        f"  [bold]Embedder:[/bold]   {config['embeddings']['provider']} / {config['embeddings']['model']}"
    )
    if provider == "qdrant":
        mode = str(config.get("vector_store", {}).get("retrieval_mode", "hybrid")).strip().lower()
        console.print(
            f"  [bold]Qdrant:[/bold]     {config['qdrant']['collection_name']} ({mode}, {count_label})"
        )
    else:
        console.print(
            f"  [bold]ChromaDB:[/bold]   {config['chromadb']['collection_name']} ({count_label})"
        )
    console.print(f"  [bold]CLAUDE.md:[/bold]  {'Loaded' if has_instructions else 'Not found (/init to create)'}")
    console.print(f"  [bold]Skills:[/bold]     {skill_count} loaded")
    console.print(f"  [bold]HITL:[/bold]       {'Enabled' if hitl_enabled else 'Disabled (--auto-approve)'}")
    console.print(f"  [bold]Guardrails:[/bold] {'Active' if guardrails_enabled else 'Disabled'}")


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


def _format_hitl_body(tool_name: str, tool_args: Any) -> str:
    """Format pending tool call details cleanly, showing colored diffs for file edits."""
    args = tool_args if isinstance(tool_args, dict) else {}
    if tool_name == "edit_file" and "old_text" in args and "new_text" in args:
        file_path = str(args.get("file_path", "<unknown>"))
        old_lines = str(args["old_text"]).splitlines()
        new_lines = str(args["new_text"]).splitlines()
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{file_path}",
                tofile=f"b/{file_path}",
                lineterm="",
                n=2,
            )
        )
        styled: list[str] = []
        for line in diff_lines[:30]:
            safe = escape(line)
            if line.startswith("+") and not line.startswith("+++"):
                styled.append(f"[green]{safe}[/green]")
            elif line.startswith("-") and not line.startswith("---"):
                styled.append(f"[red]{safe}[/red]")
            else:
                styled.append(f"[dim]{safe}[/dim]")
        if len(diff_lines) > 30:
            styled.append(f"[dim]... ({len(diff_lines) - 30} more diff lines)[/dim]")
        return (
            f"[bold yellow]Tool:[/bold yellow] [bold]{escape(tool_name)}[/bold]\n"
            f"[bold yellow]File:[/bold yellow] {escape(file_path)}\n"
            + ("\n".join(styled) if styled else "[dim](no changes)[/dim]")
        )

    if tool_name == "write_file" and "content" in args:
        file_path = str(args.get("file_path", "<unknown>"))
        content_lines = str(args["content"]).splitlines()
        preview = "\n".join(escape(line) for line in content_lines[:18])
        extra = f"\n[dim]... ({len(content_lines) - 18} more lines)[/dim]" if len(content_lines) > 18 else ""
        return (
            f"[bold yellow]Tool:[/bold yellow] [bold]{escape(tool_name)}[/bold]\n"
            f"[bold yellow]File:[/bold yellow] {escape(file_path)}\n"
            f"[bold yellow]Preview:[/bold yellow]\n{preview}{extra}"
        )

    formatted_args = escape(json.dumps(args or tool_args, indent=2, default=str))
    return (
        f"[bold yellow]Tool:[/bold yellow] [bold]{escape(tool_name)}[/bold]\n"
        f"[bold yellow]Args:[/bold yellow]\n{formatted_args}"
    )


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
        header = f"Human Approval Required ({idx + 1}/{total})" if total > 1 else "Human Approval Required"
        console.print(
            Panel.fit(
                _format_hitl_body(tool_name, tool_args),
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


def _summarize_tool_args(tool_args: dict[str, Any]) -> str:
    """Format a compact single-line summary of tool arguments for live activity feedback."""
    if not tool_args:
        return ""
    pairs = []
    for key, val in list(tool_args.items())[:2]:
        rendered = str(val).replace("\n", " ")
        if len(rendered) > 48:
            rendered = f"{rendered[:45]}..."
        pairs.append(f"{key}={rendered!r}")
    return ", ".join(pairs)


async def _execute_ask(
    question: str,
    agent,
    thread_id: str = "default",
    *,
    approval_handler: Any = None,
) -> None:
    logger.info("Ask command received: %s", question)
    console.print(f"[dim]Thinking: {escape(question)}...[/dim]\n")
    stream_state = {"has_output": False, "saw_tool": False}

    def _on_tool_call(tool_name: str, tool_args: dict[str, Any]) -> None:
        if stream_state["has_output"] and not stream_state["saw_tool"]:
            console.print()
        summary = escape(_summarize_tool_args(tool_args))
        console.print(f"[dim]  * Calling [bold]{escape(tool_name)}[/bold]({summary})[/dim]")
        stream_state["saw_tool"] = True

    try:
        if stream_query is not _DEFAULT_STREAM_QUERY:
            for token in stream_query(question, thread_id=thread_id, agent=agent):
                console.print(token, end="", markup=False, highlight=False)
                sys.stdout.flush()
                stream_state["has_output"] = True
        else:
            stream_kwargs: dict[str, Any] = {}
            if approval_handler is not None and _accepts_kwarg(astream_query, "approval_handler"):
                stream_kwargs["approval_handler"] = approval_handler
            if _accepts_kwarg(astream_query, "on_tool_call"):
                stream_kwargs["on_tool_call"] = _on_tool_call
            async for token in astream_query(question, thread_id=thread_id, agent=agent, **stream_kwargs):
                if stream_state["saw_tool"] and not stream_state["has_output"]:
                    console.print()
                console.print(token, end="", markup=False, highlight=False)
                sys.stdout.flush()
                stream_state["has_output"] = True
        if stream_state["has_output"]:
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
    accepts_model_guardrails = _accepts_kwarg(build_agent, "use_model_guardrails")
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
            if accepts_model_guardrails:
                mb_cfg = config.get("guardrails", {}).get("model_based", {})
                build_kwargs["use_model_guardrails"] = bool(mb_cfg.get("enabled", True))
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

        skill_count = len(get_registry().skill_names)
        instructions_hint = "CLAUDE.md loaded" if load_project_instructions() else "no CLAUDE.md (/init to create)"
        hitl_hint = "auto-approve" if auto_approve else "HITL active"
        guard_hint = "Guardrails ON" if config.get("guardrails", {}).get("enabled", True) else "Guardrails OFF"
        console.print(f"[dim]Context: {instructions_hint} | {skill_count} skill(s) | {hitl_hint} | {guard_hint}[/dim]")
        console.print(
            "Ask anything directly, or type [bold]'/help'[/bold] for commands and [bold]'/exit'[/bold] to quit\n"
        )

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
                _print_status(index, thread_id=session_id, auto_approve=auto_approve)

            elif lowered == "/skills":
                _print_skills()

            elif lowered == "/tools":
                _print_tools(agent, auto_approve=auto_approve)

            elif lowered == "/guardrails":
                _print_guardrails(auto_approve=auto_approve)

            elif lowered == "/init" or lowered.startswith("/init "):
                force_init = "--force" in lowered.split()
                target, created = generate_project_instructions(overwrite=force_init)
                if created:
                    console.print(f"[green]Created {target} (takes effect on next session start).[/green]")
                else:
                    console.print(f"[yellow]{target} already exists. Run '/init --force' to overwrite.[/yellow]")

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

            elif user_input.startswith("/"):
                logger.warning("Unknown command received: %s", user_input)
                console.print("[yellow]Unknown command.[/yellow]")
                _print_help()

            else:
                await _execute_ask(user_input, agent, thread_id=session_id, approval_handler=approval_handler)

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
