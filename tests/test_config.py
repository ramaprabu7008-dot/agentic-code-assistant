from pathlib import Path

import pytest

from educosys_claude.config import load_config


def test_load_default_config():
    cfg = load_config()
    assert cfg["llm"]["provider"]
    assert cfg["llm"]["model"]
    assert cfg["embeddings"]["provider"]
    assert cfg["chromadb"]["collection_name"]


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
