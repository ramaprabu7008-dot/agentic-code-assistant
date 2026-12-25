from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from educosys_claude.context.indexers import factory as indexer_factory
from educosys_claude.context.indexers import semantic_chroma, semantic_qdrant
from educosys_claude.context.retrievers import factory as retriever_factory
from educosys_claude.context.retrievers import semantic_chroma as chroma_retriever
from educosys_claude.context.retrievers import semantic_qdrant as qdrant_retriever


class _DeterministicEmbedder(Embeddings):
    """Offline bag-of-keywords embedder for fast deterministic Qdrant tests."""

    _KEYWORDS = ("auth", "login", "billing", "invoice", "logger", "database", "config")

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(kw)) + 0.01 for kw in self._KEYWORDS]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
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


def test_qdrant_empty_or_missing_collection_retrieve():
    client = QdrantClient(":memory:")
    embedder = _DeterministicEmbedder()
    assert (
        qdrant_retriever.retrieve("auth", k=5, client=client, embedder=embedder, collection_name="missing_col") == []
    )


def test_factories_dispatch_by_provider(monkeypatch):
    monkeypatch.setitem(indexer_factory.config["vector_store"], "provider", "qdrant")
    assert indexer_factory.get_indexer() is semantic_qdrant.index_codebase
    assert indexer_factory.get_index_inspector() is semantic_qdrant.show_index
    assert retriever_factory.get_retriever() is qdrant_retriever.retrieve

    monkeypatch.setitem(indexer_factory.config["vector_store"], "provider", "chromadb")
    assert indexer_factory.get_indexer() is semantic_chroma.index_codebase
    assert indexer_factory.get_index_inspector() is semantic_chroma.show_index
    assert retriever_factory.get_retriever() is chroma_retriever.retrieve

    monkeypatch.setitem(indexer_factory.config["vector_store"], "provider", "invalid_db")
    with pytest.raises(ValueError, match="Unsupported vector store provider"):
        indexer_factory.get_indexer()
    with pytest.raises(ValueError, match="Unsupported vector store provider"):
        retriever_factory.get_retriever()
