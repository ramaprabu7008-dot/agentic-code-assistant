from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _ProviderModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    base_url: str | None = None
    temperature: float = 0.0
    reasoning: bool | None = None
    num_ctx: int | None = None
    num_thread: int | None = None
    keep_alive: str | int | None = None


class _VectorStoreConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = Field(default="chromadb", min_length=1)
    retrieval_mode: str = Field(default="hybrid", min_length=1)


class _ChromaConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    persist_dir: str = ".chromadb/"
    collection_name: str = Field(default="codebase", min_length=1)


class _QdrantConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    collection_name: str = Field(default="codebase", min_length=1)
    url: str | None = None
    persist_dir: str = ".qdrant/"


class _ElasticConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    url: str = "http://localhost:9200"
    index_name: str = "codebase"


class _Neo4jConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"


class _MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    db_path: str = Field(default=".memory/memory.db", min_length=1)
    summarize_at_tokens: int = Field(default=4000, gt=0)
    keep_last_messages: int = Field(default=20, gt=0)


class _SkillsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    skills_dir: str = Field(default=".code_assistant/skills", min_length=1)


_DEFAULT_HITL_TOOLS = (
    "delete_file",
    "run_command",
    "run_in_directory",
    "write_file",
    "append_file",
    "edit_file",
    "move_file",
)


class _HitlConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    interrupt_on: list[str] = Field(default_factory=lambda: list(_DEFAULT_HITL_TOOLS))


class _ModelBasedGuardrailConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    provider: str = Field(default="ollama", min_length=1)
    model: str = Field(default="qwen2.5:3b", min_length=1)
    base_url: str | None = "http://localhost:11434/v1"
    fail_open: bool = True
    timeout_seconds: float = Field(default=15.0, gt=0)


class _GuardrailsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    block_prompt_injection: bool = True
    redact_secrets: bool = True
    protect_sensitive_paths: bool = True
    restrict_workspace: bool = True
    max_input_chars: int = Field(default=16000, gt=0)
    model_call_limit: int = Field(default=15, gt=0)
    browser_tool_limit: int = Field(default=5, gt=0)
    model_based: _ModelBasedGuardrailConfig = Field(default_factory=_ModelBasedGuardrailConfig)


class AppConfig(BaseModel):
    """Validated runtime configuration loaded from config.yaml."""

    model_config = ConfigDict(extra="allow")

    llm: _ProviderModelConfig
    embeddings: _ProviderModelConfig
    vector_store: _VectorStoreConfig = Field(default_factory=_VectorStoreConfig)
    chromadb: _ChromaConfig = Field(default_factory=_ChromaConfig)
    qdrant: _QdrantConfig = Field(default_factory=_QdrantConfig)
    elasticsearch: _ElasticConfig = Field(default_factory=_ElasticConfig)
    neo4j: _Neo4jConfig = Field(default_factory=_Neo4jConfig)
    memory: _MemoryConfig = Field(default_factory=_MemoryConfig)
    skills: _SkillsConfig = Field(default_factory=_SkillsConfig)
    hitl: _HitlConfig = Field(default_factory=_HitlConfig)
    guardrails: _GuardrailsConfig = Field(default_factory=_GuardrailsConfig)


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate settings from code_assistant/config.yaml."""
    target = config_path or (Path(__file__).parent / "config.yaml")
    if not target.is_file():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    raw_data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise TypeError(f"Invalid YAML configuration in {target}: expected a mapping")

    validated = AppConfig.model_validate(raw_data)
    return validated.model_dump()


config = load_config()
