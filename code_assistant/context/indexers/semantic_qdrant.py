from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from code_assistant.config import config
from code_assistant.context.indexers.code_parser import get_source_files, parse_file
from code_assistant.llm.factory import get_embedder
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE = 50
_MAX_EMBED_CHARS = 6000
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def _is_local_url(url: str) -> bool:
    """Return True when url targets the local machine."""
    parsed = urlparse(url if "://" in url else f"http://{url}")
    return (parsed.hostname or "").lower() in _LOCAL_HOSTS


def _is_qdrant_reachable(url: str, *, timeout: float = 1.5) -> bool:
    """Check whether Qdrant HTTP server responds on /readyz."""
    readyz_url = f"{url.rstrip('/')}/readyz"
    try:
        with urllib.request.urlopen(readyz_url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) < 500
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _find_docker_binary() -> str | None:
    """Locate the docker CLI binary on PATH or standard Windows install path."""
    found = shutil.which("docker")
    if found:
        return found
    if os.name == "nt":
        win_cli = Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe")
        if win_cli.is_file():
            return str(win_cli)
    return None


def _find_docker_desktop_binary() -> str | None:
    """Locate Docker Desktop executable on Windows."""
    if os.name != "nt":
        return None
    candidates = (
        Path("C:/Program Files/Docker/Docker/Docker Desktop.exe"),
        Path.home() / "AppData/Local/Docker/Docker Desktop.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _is_docker_daemon_ready(docker_bin: str, *, timeout: float = 3.0) -> bool:
    """Return True when Docker Engine responds to `docker info`."""
    try:
        res = subprocess.run(
            [docker_bin, "info"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _start_docker_desktop(desktop_bin: str) -> bool:
    """Launch Docker Desktop detached so it outlives CLI subcommands."""
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True
    try:
        subprocess.Popen([desktop_bin], **popen_kwargs)
        return True
    except OSError as exc:
        logger.warning("Failed to start Docker Desktop: %s", exc)
        return False


def ensure_qdrant_running(url: str | None = None, *, wait_seconds: float = 60.0) -> bool:
    """Ensure local Docker Qdrant is running, auto-starting Docker Desktop and container if needed."""
    target_url = (url or get_qdrant_connection_params()[0]).strip().rstrip("/")
    if not target_url.startswith(("http://", "https://")):
        target_url = f"http://{target_url}"

    if not _is_local_url(target_url):
        return True
    if _is_qdrant_reachable(target_url):
        return True

    docker_bin = _find_docker_binary()
    if not docker_bin:
        logger.warning("Local Qdrant is offline at %s and 'docker' CLI was not found.", target_url)
        return False

    deadline = time.monotonic() + max(1.0, wait_seconds)
    if not _is_docker_daemon_ready(docker_bin):
        desktop_bin = _find_docker_desktop_binary()
        if not desktop_bin:
            logger.warning("Docker daemon is not running and Docker Desktop executable was not found.")
            return False
        logger.info("Qdrant is offline and Docker daemon is stopped; starting Docker Desktop...")
        if not _start_docker_desktop(desktop_bin):
            return False
        while time.monotonic() < deadline:
            if _is_docker_daemon_ready(docker_bin):
                break
            time.sleep(1.5)
        else:
            logger.warning("Timed out waiting %.1fs for Docker daemon to start.", wait_seconds)
            return False

        if _is_qdrant_reachable(target_url):
            logger.info("Qdrant is now ready at %s", target_url)
            return True

    compose_file = Path(__file__).resolve().parents[3] / "docker-compose.yml"
    cmd = (
        [docker_bin, "compose", "-f", str(compose_file), "up", "-d", "qdrant"]
        if compose_file.is_file()
        else [docker_bin, "start", "code-assistant-qdrant"]
    )
    try:
        subprocess.run(
            cmd,
            cwd=str(compose_file.parent) if compose_file.is_file() else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Failed to start Qdrant container: %s", exc)
        return False

    poll_deadline = max(deadline, time.monotonic() + 15.0)
    while time.monotonic() < poll_deadline:
        if _is_qdrant_reachable(target_url, timeout=1.5):
            logger.info("Qdrant is now ready at %s", target_url)
            return True
        time.sleep(0.5)

    logger.warning("Timed out waiting for Qdrant at %s", target_url)
    return False


def get_qdrant_connection_params(
    url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str | None, str]:
    """Resolve Qdrant URL, optional API key, and configured collection name."""
    qdrant_cfg = config.get("qdrant", {})
    resolved_url = url if url is not None else (os.getenv("QDRANT_URL") or qdrant_cfg.get("url") or "http://localhost:6333")
    raw_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY")
    resolved_key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None
    collection_name = str(qdrant_cfg.get("collection_name", "codebase"))
    return resolved_url, resolved_key, collection_name


def get_qdrant_client(
    url: str | None = None,
    api_key: str | None = None,
) -> QdrantClient:
    """Create a QdrantClient from explicit args, environment variables, or config defaults."""
    resolved_url, resolved_key, _ = get_qdrant_connection_params(url=url, api_key=api_key)
    ensure_qdrant_running(resolved_url)
    return QdrantClient(url=resolved_url, api_key=resolved_key, check_compatibility=False)


def _split_oversized_content(text: str, max_chars: int = _MAX_EMBED_CHARS) -> list[str]:
    """Split oversized chunk text along line boundaries so embeddings respect token limits."""
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    lines = text.splitlines(keepends=True)
    current: list[str] = []
    current_len = 0
    for line in lines:
        if len(line) > max_chars:
            if current:
                parts.append("".join(current))
                current = []
                current_len = 0
            for start in range(0, len(line), max_chars):
                parts.append(line[start : start + max_chars])
            continue
        if current_len + len(line) > max_chars and current:
            parts.append("".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line)
    if current:
        parts.append("".join(current))
    return parts or [text[:max_chars]]


def _build_documents(repo_path: str) -> tuple[list[Document], list[str]]:
    """Parse repository source files into LangChain Documents and deterministic UUIDv5 IDs."""
    files = get_source_files(repo_path)
    docs: list[Document] = []
    ids: list[str] = []

    for filepath in files:
        try:
            chunks = parse_file(filepath)
        except (SyntaxError, ValueError, OSError) as exc:
            logger.error("Skipping %s: %s", filepath, exc)
            continue

        for chunk in chunks:
            segments = _split_oversized_content(chunk.content)
            for part_idx, segment in enumerate(segments):
                base_id = f"{chunk.source}::{chunk.name}::{chunk.start_line}"
                raw_id = base_id if part_idx == 0 else f"{base_id}::part{part_idx}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))
                ids.append(point_id)
                docs.append(
                    Document(
                        page_content=segment,
                        metadata={
                            "source": chunk.source,
                            "name": chunk.name,
                            "type": chunk.type,
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                        },
                    )
                )
                logger.debug("Indexed %s '%s' from %s", chunk.type, chunk.name, filepath)

    return docs, ids


def index_codebase(
    repo_path: str,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    *,
    force: bool = False,
    client: QdrantClient | None = None,
    embedder: Any = None,
    url: str | None = None,
    api_key: str | None = None,
    collection_name: str | None = None,
) -> QdrantVectorStore:
    """Parse source files in repo_path, embed each chunk, and store in Qdrant.

    Skips re-indexing when the target collection already contains points unless force=True.
    """
    active_embedder = embedder if embedder is not None else get_embedder()
    resolved_url, resolved_key, default_collection = get_qdrant_connection_params(url=url, api_key=api_key)
    target_collection = collection_name or default_collection
    active_client = client if client is not None else get_qdrant_client(url=resolved_url, api_key=resolved_key)

    existing = {c.name for c in active_client.get_collections().collections}
    if not force and target_collection in existing:
        info = active_client.get_collection(target_collection)
        if info.points_count and info.points_count > 0:
            logger.info("Loaded existing Qdrant index with %d chunks", info.points_count)
            return QdrantVectorStore(
                client=active_client,
                collection_name=target_collection,
                embedding=active_embedder,
            )

    logger.info("Starting semantic indexing of %s into Qdrant collection '%s'", repo_path, target_collection)
    docs, ids = _build_documents(repo_path)

    if force and target_collection in existing:
        active_client.delete_collection(collection_name=target_collection)
        existing.remove(target_collection)

    if target_collection not in existing:
        probe_dim = len(active_embedder.embed_query("dimension probe"))
        active_client.create_collection(
            collection_name=target_collection,
            vectors_config=VectorParams(size=probe_dim, distance=Distance.COSINE),
        )

    vector_store = QdrantVectorStore(
        client=active_client,
        collection_name=target_collection,
        embedding=active_embedder,
    )
    if docs:
        vector_store.add_documents(docs, ids=ids, batch_size=batch_size)

    logger.info("Semantic indexing complete. Total chunks: %d", len(docs))
    return vector_store


def show_index(vector_store: QdrantVectorStore) -> None:
    """Display all documents stored in the Qdrant collection."""
    from rich.console import Console
    from rich.markup import escape

    console = Console()
    client = vector_store.client
    collection_name = getattr(vector_store, "collection_name", None) or config["qdrant"]["collection_name"]

    points: list[Any] = []
    offset: Any = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            with_payload=True,
            with_vectors=True,
            limit=500,
            offset=offset,
        )
        points.extend(batch)
        if offset is None:
            break

    console.print(f"\n[bold]Semantic Index (Qdrant) - {len(points)} chunks[/bold]\n")

    for idx, point in enumerate(points):
        payload = point.payload or {}
        meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload
        raw_vector = point.vector
        if isinstance(raw_vector, dict):
            raw_vector = next(iter(raw_vector.values()), [])
        emb = raw_vector if isinstance(raw_vector, list) else []

        source = escape(str(meta.get("source", "?")))
        name = escape(str(meta.get("name", "?")))
        chunk_type = escape(str(meta.get("type", "?")))
        start_line = meta.get("start_line", "?")
        end_line = meta.get("end_line", "?")
        code_preview = escape(str(payload.get("page_content", ""))[:300])

        console.print(f"[bold cyan]--- Chunk {idx + 1} -----------------------------------------------[/bold cyan]")
        console.print(f"  File     : {source}")
        console.print(f"  Name     : {name} ({chunk_type})")
        console.print(f"  Lines    : {start_line} - {end_line}")
        if emb:
            preview_dims = ", ".join(f"{v:.4f}" for v in emb[:5])
            console.print(f"  Embedding: [{preview_dims}...] ({len(emb)} dims)")
        else:
            console.print("  Embedding: (not stored)")
        console.print(f"  Code     :\n[dim]{code_preview}[/dim]\n")
