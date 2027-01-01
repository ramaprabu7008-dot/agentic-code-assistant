import subprocess
import urllib.error
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_qdrant import RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

from code_assistant.context.indexers import factory as indexer_factory
from code_assistant.context.indexers import hybrid_qdrant, semantic_chroma, semantic_qdrant
from code_assistant.context.retrievers import factory as retriever_factory
from code_assistant.context.retrievers import hybrid_qdrant as hybrid_retriever
from code_assistant.context.retrievers import semantic_chroma as chroma_retriever
from code_assistant.context.retrievers import semantic_qdrant as qdrant_retriever


class _DeterministicEmbedder(Embeddings):
    """Offline bag-of-keywords embedder for fast deterministic Qdrant tests."""

    _KEYWORDS = ("auth", "login", "billing", "invoice", "logger", "database", "config")

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(kw)) + 0.01 for kw in self._KEYWORDS]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


class _DeterministicSparseEmbedder(SparseEmbeddings):
    """Offline sparse BM25-like encoder mapping unique lowercase tokens to sorted indices."""

    def embed_query(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for raw_word in text.lower().replace("(", " ").replace(")", " ").replace("_", " ").split():
            token = raw_word.strip(".,:'\"")
            if token:
                idx = sum(ord(ch) * (pos + 1) for pos, ch in enumerate(token)) % 10000
                counts[idx] = counts.get(idx, 0.0) + 1.0
        if not counts:
            return SparseVector(indices=[0], values=[0.0])
        sorted_items = sorted(counts.items())
        return SparseVector(
            indices=[idx for idx, _ in sorted_items],
            values=[val for _, val in sorted_items],
        )

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self.embed_query(t) for t in texts]


def test_split_oversized_content():
    big_text = ("line_of_code = 1\n") * 500
    parts = semantic_qdrant._split_oversized_content(big_text, max_chars=500)
    assert len(parts) > 1
    assert "".join(parts) == big_text
    assert all(len(part) <= 500 for part in parts)


def test_qdrant_index_skip_force_retrieve_and_show_index(tmp_path: Path, capsys):
    client = QdrantClient(":memory:")
    embedder = _DeterministicEmbedder()

    repo = tmp_path / "repo"
    repo.mkdir()
    auth_file = repo / "auth.py"
    auth_file.write_text(
        "def authenticate_user():\n    # handles [dim]bracket[/dim] markup\n    return 'auth login'\n",
        encoding="utf-8",
    )
    (repo / "billing.py").write_text("def charge_invoice():\n    return 'billing invoice'\n", encoding="utf-8")

    vs = semantic_qdrant.index_codebase(
        str(repo),
        batch_size=2,
        client=client,
        embedder=embedder,
        collection_name="test_codebase",
    )
    assert client.get_collection("test_codebase").points_count == 2

    hits = qdrant_retriever.retrieve("auth login", k=2, vector_store=vs, embedder=embedder)
    assert hits and hits[0]["name"] == "authenticate_user"
    assert hits[0]["type"] == "function"
    assert hits[0]["start_line"] == 1
    assert "score" in hits[0] and "distance" in hits[0]

    assert qdrant_retriever.retrieve("   ", k=5, vector_store=vs, embedder=embedder) == []
    assert qdrant_retriever.retrieve("auth", k=0, vector_store=vs, embedder=embedder) == []

    # show_index must unwrap nested metadata payload and escape Rich markup brackets cleanly
    semantic_qdrant.show_index(vs)
    captured = capsys.readouterr()
    assert "authenticate_user" in captured.out
    assert "charge_invoice" in captured.out

    # Add another function and verify force=False skips re-indexing while force=True rebuilds
    (repo / "config_mod.py").write_text("def load_config():\n    return 'config database'\n", encoding="utf-8")
    semantic_qdrant.index_codebase(
        str(repo),
        force=False,
        client=client,
        embedder=embedder,
        collection_name="test_codebase",
    )
    assert client.get_collection("test_codebase").points_count == 2

    semantic_qdrant.index_codebase(
        str(repo),
        force=True,
        client=client,
        embedder=embedder,
        collection_name="test_codebase",
    )
    assert client.get_collection("test_codebase").points_count == 3


def test_hybrid_qdrant_index_retrieve_show_and_schema_rebuild(tmp_path: Path, capsys):
    client = QdrantClient(":memory:")
    dense_embedder = _DeterministicEmbedder()
    sparse_embedder = _DeterministicSparseEmbedder()

    repo = tmp_path / "hybrid_repo"
    repo.mkdir()
    (repo / "auth.py").write_text(
        "def verify_jwt_token():\n    # supports [bold]bracket[/bold] safety\n    return 'auth login'\n",
        encoding="utf-8",
    )
    (repo / "billing.py").write_text("def charge_invoice():\n    return 'billing invoice'\n", encoding="utf-8")

    # Build a dense-only collection first to verify automatic rebuild when switching to HYBRID
    semantic_qdrant.index_codebase(
        str(repo),
        client=client,
        embedder=dense_embedder,
        collection_name="hybrid_codebase",
    )
    # Hybrid retriever should still gracefully fall back to DENSE on dense-only collection
    fallback_hits = hybrid_retriever.retrieve(
        "auth login",
        k=2,
        client=client,
        embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        retrieval_mode=RetrievalMode.HYBRID,
        collection_name="hybrid_codebase",
    )
    assert fallback_hits and fallback_hits[0]["name"] == "verify_jwt_token"

    # Now run hybrid_qdrant.index_codebase without force=True -> detects missing sparse config and rebuilds!
    vs = hybrid_qdrant.index_codebase(
        str(repo),
        batch_size=2,
        client=client,
        embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        retrieval_mode=RetrievalMode.HYBRID,
        collection_name="hybrid_codebase",
    )
    info = client.get_collection("hybrid_codebase")
    assert info.points_count == 2
    assert "langchain-sparse" in (info.config.params.sparse_vectors or {})

    hybrid_hits = hybrid_retriever.retrieve(
        "verify_jwt_token auth login",
        k=2,
        vector_store=vs,
        embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        retrieval_mode=RetrievalMode.HYBRID,
    )
    assert hybrid_hits and hybrid_hits[0]["name"] == "verify_jwt_token"

    hybrid_qdrant.show_index(vs)
    out = capsys.readouterr().out
    assert "Hybrid Index (Qdrant)" in out
    assert "verify_jwt_token" in out


def test_hybrid_qdrant_sparse_only_mode(tmp_path: Path):
    client = QdrantClient(":memory:")
    sparse_embedder = _DeterministicSparseEmbedder()

    repo = tmp_path / "sparse_repo"
    repo.mkdir()
    (repo / "parser.py").write_text("def parse_tokens():\n    return ['tok']\n", encoding="utf-8")

    vs = hybrid_qdrant.index_codebase(
        str(repo),
        client=client,
        sparse_embedder=sparse_embedder,
        retrieval_mode=RetrievalMode.SPARSE,
        collection_name="sparse_codebase",
    )
    hits = hybrid_retriever.retrieve(
        "parse_tokens",
        k=1,
        vector_store=vs,
        sparse_embedder=sparse_embedder,
        retrieval_mode=RetrievalMode.SPARSE,
    )
    assert len(hits) == 1
    assert hits[0]["name"] == "parse_tokens"


def test_qdrant_empty_or_missing_collection_retrieve():
    client = QdrantClient(":memory:")
    embedder = _DeterministicEmbedder()
    sparse_embedder = _DeterministicSparseEmbedder()
    assert (
        qdrant_retriever.retrieve("auth", k=5, client=client, embedder=embedder, collection_name="missing_col") == []
    )
    assert (
        hybrid_retriever.retrieve(
            "auth",
            k=5,
            client=client,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            retrieval_mode=RetrievalMode.HYBRID,
            collection_name="missing_col",
        )
        == []
    )


def test_factories_dispatch_by_provider_and_mode(monkeypatch):
    monkeypatch.setitem(indexer_factory.config["vector_store"], "provider", "qdrant")
    monkeypatch.setitem(indexer_factory.config["vector_store"], "retrieval_mode", "dense")
    assert indexer_factory.get_indexer() is semantic_qdrant.index_codebase
    assert indexer_factory.get_index_inspector() is semantic_qdrant.show_index
    assert retriever_factory.get_retriever() is qdrant_retriever.retrieve

    monkeypatch.setitem(indexer_factory.config["vector_store"], "retrieval_mode", "hybrid")
    assert indexer_factory.get_indexer() is hybrid_qdrant.index_codebase
    assert indexer_factory.get_index_inspector() is hybrid_qdrant.show_index
    assert retriever_factory.get_retriever() is hybrid_retriever.retrieve

    monkeypatch.setitem(indexer_factory.config["vector_store"], "provider", "chromadb")
    assert indexer_factory.get_indexer() is semantic_chroma.index_codebase
    assert indexer_factory.get_index_inspector() is semantic_chroma.show_index
    assert retriever_factory.get_retriever() is chroma_retriever.retrieve

    monkeypatch.setitem(indexer_factory.config["vector_store"], "provider", "invalid_db")
    with pytest.raises(ValueError, match="Unsupported vector store provider"):
        indexer_factory.get_indexer()
    with pytest.raises(ValueError, match="Unsupported vector store provider"):
        retriever_factory.get_retriever()


def test_ensure_qdrant_running_skips_remote_and_already_reachable(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))

    assert semantic_qdrant.ensure_qdrant_running("https://cloud.qdrant.io:6333") is True
    assert calls == []

    monkeypatch.setattr(semantic_qdrant, "_is_qdrant_reachable", lambda url, timeout=1.5: True)
    assert semantic_qdrant.ensure_qdrant_running("http://localhost:6333") is True
    assert calls == []


def test_ensure_qdrant_running_starts_container_and_docker_desktop(monkeypatch):
    state = {"reachable_checks": 0, "daemon_checks": 0}
    ran_cmds: list[list[str]] = []
    launched_desktop: list[str] = []

    def _fake_reachable(url: str, *, timeout: float = 1.5) -> bool:
        state["reachable_checks"] += 1
        return state["reachable_checks"] >= 3

    def _fake_daemon_ready(_bin: str, *, timeout: float = 3.0) -> bool:
        state["daemon_checks"] += 1
        return state["daemon_checks"] >= 2

    monkeypatch.setattr(semantic_qdrant, "_is_qdrant_reachable", _fake_reachable)
    monkeypatch.setattr(semantic_qdrant, "_find_docker_binary", lambda: "docker")
    monkeypatch.setattr(semantic_qdrant, "_find_docker_desktop_binary", lambda: "Docker Desktop.exe")
    monkeypatch.setattr(semantic_qdrant, "_is_docker_daemon_ready", _fake_daemon_ready)
    monkeypatch.setattr(semantic_qdrant, "_start_docker_desktop", lambda exe: launched_desktop.append(exe) or True)
    monkeypatch.setattr(semantic_qdrant.time, "sleep", lambda _s: None)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: ran_cmds.append(cmd))

    assert semantic_qdrant.ensure_qdrant_running("http://localhost:6333", wait_seconds=5.0) is True
    assert launched_desktop == ["Docker Desktop.exe"]
    assert ran_cmds and ran_cmds[0][:3] == ["docker", "compose", "-f"]
    assert ran_cmds[0][-1] == "qdrant"


def test_ensure_qdrant_running_handles_missing_docker_and_urlopen_error(monkeypatch):
    def _fail(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(semantic_qdrant.urllib.request, "urlopen", _fail)
    assert semantic_qdrant._is_qdrant_reachable("http://localhost:6333") is False

    monkeypatch.setattr(semantic_qdrant, "_find_docker_binary", lambda: None)
    assert semantic_qdrant.ensure_qdrant_running("http://localhost:6333") is False
