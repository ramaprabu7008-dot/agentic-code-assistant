from pathlib import Path

import pytest

from code_assistant.config import load_config


def test_load_default_config():
    cfg = load_config()
    assert cfg["llm"]["provider"]
    assert cfg["llm"]["model"]
    assert cfg["embeddings"]["provider"]
    assert cfg["vector_store"]["provider"] == "qdrant"
    assert cfg["vector_store"]["retrieval_mode"] == "hybrid"
    assert cfg["memory"]["db_path"] == ".memory/memory.db"
    assert cfg["memory"]["summarize_at_tokens"] == 4000
    assert cfg["memory"]["keep_last_messages"] == 20
    assert cfg["chromadb"]["collection_name"]
    assert cfg["qdrant"]["collection_name"] == "codebase"
    assert cfg["skills"]["skills_dir"] == ".code_assistant/skills"
    assert cfg["hitl"]["enabled"] is True
    assert "delete_file" in cfg["hitl"]["interrupt_on"]
    assert cfg["guardrails"]["enabled"] is True
    assert cfg["guardrails"]["block_prompt_injection"] is True
    assert cfg["guardrails"]["redact_secrets"] is True
    assert cfg["guardrails"]["protect_sensitive_paths"] is True
    assert cfg["guardrails"]["restrict_workspace"] is True
    assert cfg["guardrails"]["model_based"]["enabled"] is True
    assert cfg["guardrails"]["model_based"]["model"] == "qwen2.5:3b"


def test_load_config_validates_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_load_config_rejects_non_mapping(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just-a-list\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(bad)


def test_load_config_preserves_extra_keys(tmp_path: Path):
    custom = tmp_path / "config.yaml"
    custom.write_text(
        "llm:\n  provider: ollama\n  model: qwen3:8b\n"
        "embeddings:\n  provider: ollama\n  model: nomic-embed-text\n"
        "custom_feature:\n  enabled: true\n",
        encoding="utf-8",
    )
    cfg = load_config(custom)
    assert cfg["custom_feature"]["enabled"] is True


def test_qdrant_package_available():
    from langchain_qdrant import QdrantVectorStore

    assert QdrantVectorStore is not None
