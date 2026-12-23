from __future__ import annotations

from typing import Any

from educosys_claude.config import config
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)


def _ollama_base_url(cfg: dict[str, Any]) -> str | None:
    """Strip OpenAI-style /v1 suffix so native Ollama clients hit Ollama's root URL."""
    raw_url = cfg.get("base_url")
    if not raw_url:
        return None
    cleaned = str(raw_url).strip().rstrip("/")
    return cleaned.removesuffix("/v1")


def get_llm():
    """Return the configured LangChain chat model."""
    llm_cfg = config["llm"]
    provider = str(llm_cfg["provider"]).strip().lower()
    model = str(llm_cfg["model"]).strip()
    temperature = float(llm_cfg.get("temperature", 0.0))
    logger.info("Using LLM provider: %s, model: %s", provider, model)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {"model": model, "temperature": temperature}
        base_url = _ollama_base_url(llm_cfg)
        if base_url:
            kwargs["base_url"] = base_url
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

        kwargs: dict[str, Any] = {"model": model}
        base_url = _ollama_base_url(emb_cfg)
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
