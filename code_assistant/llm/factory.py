from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from code_assistant.config import config
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_DEFAULT_OLLAMA_URL = "http://localhost:11434"


def _ollama_base_url(cfg: dict[str, Any]) -> str | None:
    """Strip OpenAI-style /v1 suffix so native Ollama clients hit Ollama's root URL."""
    raw_url = cfg.get("base_url")
    if not raw_url:
        return None
    cleaned = str(raw_url).strip().rstrip("/")
    return cleaned.removesuffix("/v1")


def _is_local_url(url: str) -> bool:
    """Return True when url points to the local loopback host."""
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").lower()
    return host in _LOCAL_HOSTS


def _is_ollama_reachable(root_url: str, *, timeout: float = 1.5) -> bool:
    """Check whether the Ollama HTTP API responds on /api/tags."""
    tags_url = f"{root_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) < 500
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _find_ollama_binary() -> str | None:
    """Locate the ollama CLI binary via PATH or standard Windows install locations."""
    found = shutil.which("ollama")
    if found:
        return found
    if os.name == "nt":
        candidates = (
            Path("D:/appdata/Ollama/ollama.exe"),
            Path.home() / "AppData/Local/Programs/Ollama/ollama.exe",
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return None


def ensure_ollama_running(
    base_url: str | None = None,
    *,
    wait_seconds: float = 12.0,
) -> bool:
    """Ensure a local Ollama server is running, starting `ollama serve` detached if needed."""
    root_url = (base_url or os.getenv("OLLAMA_HOST") or _DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if not root_url.startswith(("http://", "https://")):
        root_url = f"http://{root_url}"

    if not _is_local_url(root_url):
        return True
    if _is_ollama_reachable(root_url):
        return True

    binary = _find_ollama_binary()
    if not binary:
        logger.warning("Local Ollama is unreachable at %s and 'ollama' binary was not found.", root_url)
        return False

    env = os.environ.copy()
    if not env.get("OLLAMA_MODELS"):
        for models_dir in (
            Path("D:/appdata/MovedFromC/ollama_models"),
            Path("D:/appdata/Ollama/models"),
        ):
            if models_dir.is_dir():
                env["OLLAMA_MODELS"] = str(models_dir)
                break
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    env.setdefault("OLLAMA_KEEP_ALIVE", "15m")

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True

    logger.info("Ollama not running at %s; auto-starting '%s serve'...", root_url, binary)
    try:
        subprocess.Popen([binary, "serve"], **popen_kwargs)
    except OSError as exc:
        logger.warning("Failed to auto-start Ollama: %s", exc)
        return False

    deadline = time.monotonic() + max(0.5, wait_seconds)
    while time.monotonic() < deadline:
        if _is_ollama_reachable(root_url, timeout=1.0):
            logger.info("Ollama server is now ready at %s", root_url)
            return True
        time.sleep(0.4)

    logger.warning("Timed out waiting %.1fs for Ollama server at %s", wait_seconds, root_url)
    return False


def get_llm():
    """Return the configured LangChain chat model."""
    llm_cfg = config["llm"]
    provider = str(llm_cfg["provider"]).strip().lower()
    model = str(llm_cfg["model"]).strip()
    temperature = float(llm_cfg.get("temperature", 0.0))
    logger.info("Using LLM provider: %s, model: %s", provider, model)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        base_url = _ollama_base_url(llm_cfg)
        ensure_ollama_running(base_url)
        kwargs: dict[str, Any] = {"model": model, "temperature": temperature}
        if base_url:
            kwargs["base_url"] = base_url
        for opt_key in ("reasoning", "num_ctx", "num_thread", "keep_alive"):
            opt_val = llm_cfg.get(opt_key)
            if opt_val is not None:
                kwargs[opt_key] = opt_val
        return ChatOllama(**kwargs)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature)

    raise ValueError(f"Unsupported LLM provider: {provider!r}")


def get_embedder():
    """Return the configured LangChain embedding model."""
    emb_cfg = config["embeddings"]
    provider = str(emb_cfg["provider"]).strip().lower()
    model = str(emb_cfg["model"]).strip()
    logger.info("Using embeddings provider: %s, model: %s", provider, model)

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        base_url = _ollama_base_url(emb_cfg)
        ensure_ollama_running(base_url)
        kwargs: dict[str, Any] = {"model": model}
        if base_url:
            kwargs["base_url"] = base_url
        return OllamaEmbeddings(**kwargs)

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=model)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model)

    raise ValueError(f"Unsupported embeddings provider: {provider!r}")
