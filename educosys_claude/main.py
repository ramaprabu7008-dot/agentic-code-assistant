from __future__ import annotations

import argparse
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.prompt import Prompt

# Load .env before importing package modules so env-dependent SDKs pick up settings.
load_dotenv(override=False)
_PACKAGE_ENV = Path(__file__).resolve().parent.parent / ".env"
if _PACKAGE_ENV.is_file():
    load_dotenv(dotenv_path=_PACKAGE_ENV, override=False)

from educosys_claude.agent.factory import build_agent
from educosys_claude.agent.orchestrator import handle_query
from educosys_claude.config import config
from educosys_claude.context.indexers.semantic_chroma import (
    get_chroma_collection,
    index_codebase,
)
from educosys_claude.llm.factory import get_embedder, get_llm
from educosys_claude.observability.logger import configure_logging, get_logger

console = Console()
logger = get_logger(__name__)


def _get_version() -> str:
    """Return installed package version."""
    try:
        return pkg_version("claud-project-1")
    except PackageNotFoundError:
        return "0.1.0"


def _format_runtime_error(exc: Exception) -> str:
    """Turn low-level connection errors into actionable hints for the user."""
    msg = str(exc)
    lowered = msg.lower()
    if "connect" in type(exc).__name__.lower() or "refused" in lowered or "11434" in lowered:
        return (
            f"{msg} — check that your configured model provider "
            f"({config['llm']['provider']} / {config['embeddings']['provider']}) is running."
        )
    return msg


def get_or_create_index():
    """Load existing ChromaDB index or index the current working directory."""
    collection = get_chroma_collection()
    count = collection.count()

    if count > 0:
        logger.info("Loaded existing index with %d chunks", count)
        console.print(f"[dim]Loaded existing index - {count} chunks[/dim]")
        return collection

    repo_path = str(Path.cwd())
    logger.info("Indexing repo: %s", repo_path)
    console.print(f"[dim]Indexing {repo_path}...[/dim]")
    return index_codebase(repo_path)


def show_semantic_index(collection) -> None:
    """Display stored chunks, metadata, and embedding vector previews from ChromaDB."""
    total = collection.count()
    if total == 0:
        console.print("[yellow]Semantic index is empty. Run '/index <path>' first.[/yellow]")
        return

    results = collection.get(include=["documents", "metadatas", "embeddings"])
    docs = results.get("documents")
    metas = results.get("metadatas")
    embs = results.get("embeddings")

    docs_list = docs if docs is not None else []
    metas_list = metas if metas is not None else []
    embs_list = embs if embs is not None else []

    console.print(f"\n[bold]Semantic Index - {total} chunks[/bold]\n")

    for i, (doc, meta, emb) in enumerate(zip(docs_list, metas_list, embs_list, strict=False)):
        info = meta or {}
        emb_preview = ", ".join(f"{v:.4f}" for v in emb[:5]) if emb is not None else ""
        emb_dims = len(emb) if emb is not None else 0
        doc_text = doc or ""

        console.print(f"[bold cyan]── Chunk {i + 1} ─────────────────────────[/bold cyan]")
        console.print(f"  File     : {info.get('source', '-')}")
        console.print(f"  Name     : {info.get('name', '-')} ({info.get('type', '-')})")
        console.print(f"  Lines    : {info.get('start_line', '-')} - {info.get('end_line', '-')}")
        console.print(f"  Embedding: [{emb_preview}...] ({emb_dims} dims)")
        console.print(f"  Code     :\n[dim]{escape(doc_text[:300])}[/dim]\n")


def initialize():
    """Bootstrap LLM, embedder, and index before the REPL starts."""
    llm = get_llm()
    embedder = get_embedder()
    console.print(f"[dim]LLM: {config['llm']['provider']} / {config['llm']['model']}[/dim]")
    console.print(
        f"[dim]Embedder: {config['embeddings']['provider']} / {config['embeddings']['model']}[/dim]"
    )

    collection = get_or_create_index()
    console.print(f"[green]✓ Ready - {collection.count()} chunks indexed[/green]\n")
    return llm, embedder, collection


def _print_help() -> None:
    console.print("[yellow]Available commands:[/yellow]")
    console.print("  [bold]/ask <question>[/bold]        - ask a question about the codebase")
    console.print("  [bold]/index [path][/bold]          - index or re-index a codebase")
    console.print("  [bold]/show_semantic_index[/bold]   - show all chunks in the semantic index")
    console.print("  [bold]/status[/bold]                - show current workspace, models, and index count")
    console.print("  [bold]/help[/bold]                  - show this command list")
    console.print("  [bold]/exit[/bold]                  - quit the assistant")


def _print_status(collection) -> None:
    console.print(f"  [bold]Workspace:[/bold] {Path.cwd()}")
    console.print(f"  [bold]LLM:[/bold]       {config['llm']['provider']} / {config['llm']['model']}")
    console.print(
        f"  [bold]Embedder:[/bold]  {config['embeddings']['provider']} / {config['embeddings']['model']}"
    )
    console.print(
        f"  [bold]ChromaDB:[/bold]  {config['chromadb']['collection_name']} ({collection.count()} chunks)"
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
        prog="educosys_claude",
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
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"educosys_claude {_get_version()}",
    )
    return parser


def _execute_ask(question: str, agent) -> None:
    logger.info("Ask command received: %s", question)
    console.print(f"[dim]Searching for: {question}...[/dim]")
    try:
        answer = handle_query(question, agent=agent)
        console.print()
        console.print(Markdown(answer))
        console.print()
    except Exception as exc:
        logger.error("Query failed: %s", exc)
        console.print(f"[red]Query error: {_format_runtime_error(exc)}[/red]")


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for Educosys Claude."""
    args = _build_arg_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)

    raw_target = args.path
    if args.index_target is not None and args.index_target != ".":
        raw_target = args.index_target

    if not _apply_target_directory(raw_target):
        return 1

    logger.info("Starting Educosys Claude in %s", Path.cwd())
    console.print("\n[bold blue]Educosys Claude[/bold blue] - RAG-powered code assistant")
    console.print(f"[dim]Workspace: {Path.cwd()}[/dim]")

    if args.index_target is not None:
        try:
            collection = index_codebase(str(Path.cwd()))
            console.print(f"[green]✓ Ready - {collection.count()} chunks indexed[/green]")
            return 0
        except Exception as exc:
            logger.error("Indexing failed: %s", exc)
            console.print(f"[red]Indexing error: {_format_runtime_error(exc)}[/red]")
            return 1

    try:
        llm, _embedder, collection = initialize()
        agent = build_agent(llm)
    except Exception as exc:
        logger.error("Initialization failed: %s", exc)
        console.print(f"[red]Startup error: {_format_runtime_error(exc)}[/red]")
        return 1

    if args.question is not None:
        cleaned_question = args.question.strip()
        if not cleaned_question:
            console.print("[yellow]Please provide a non-empty question with --ask.[/yellow]")
            return 1
        _execute_ask(cleaned_question, agent)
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
            _print_status(collection)

        elif lowered == "/ask" or lowered.startswith("/ask "):
            question = user_input[4:].strip()
            if not question:
                console.print("[yellow]Please provide a question after /ask.[/yellow]")
                continue
            _execute_ask(question, agent)

        elif lowered == "/show_semantic_index":
            logger.info("Showing semantic index")
            show_semantic_index(collection)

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
                collection = index_codebase(str(target_path))
                console.print(f"[green]✓ Ready - {collection.count()} chunks indexed[/green]")
            except Exception as exc:
                logger.error("Indexing failed: %s", exc)
                console.print(f"[red]Indexing error: {_format_runtime_error(exc)}[/red]")

        else:
            logger.warning("Unknown command received: %s", user_input)
            console.print("[yellow]Unknown command.[/yellow]")
            _print_help()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
