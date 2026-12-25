from pathlib import Path

import chromadb

from educosys_claude.context.indexers.code_parser import ParsedChunk
from educosys_claude.context.indexers.semantic_chroma import _prepare_chunks, index_codebase, show_index
from educosys_claude.context.retrievers.semantic_chroma import retrieve


class _DeterministicEmbedder:
    """Offline 4-dim bag-of-keywords embedder for fast deterministic ChromaDB tests."""

    _KEYWORDS = ("auth", "login", "billing", "invoice", "logger", "database", "config")

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(kw)) + 0.01 for kw in self._KEYWORDS]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


def test_prepare_chunks_dedup_and_split():
    chunks = [
        ParsedChunk(name="anon", type="function", content="() => 1", source="a.js", start_line=5, end_line=5),
        ParsedChunk(name="anon", type="function", content="() => 2", source="a.js", start_line=5, end_line=5),
        ParsedChunk(name="huge", type="class", content="x" * 13000, source="b.py", start_line=1, end_line=100),
    ]
    prepared = _prepare_chunks(chunks, max_chars=6000)
    ids = [doc_id for doc_id, _ in prepared]
    assert len(ids) == len(set(ids))
    assert len(prepared) == 5


def test_index_retrieve_and_stale_pruning(tmp_path: Path):
    client = chromadb.PersistentClient(path=str(tmp_path / ".chromadb"))
    col = client.get_or_create_collection("test_codebase")
    embedder = _DeterministicEmbedder()

    repo = tmp_path / "repo"
    sub_a = repo / "auth"
    sub_b = repo / "billing"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    auth_file = sub_a / "service.py"
    auth_file.write_text(
        "def authenticate_user():\n    return 'auth login'\n\n"
        "def legacy_token():\n    return 'old auth'\n",
        encoding="utf-8",
    )
    (sub_b / "pay.py").write_text("def charge_invoice():\n    return 'billing invoice'\n", encoding="utf-8")

    index_codebase(str(repo), batch_size=2, collection=col, embedder=embedder)
    assert col.count() == 3

    hits = retrieve("auth login", k=2, collection=col, embedder=embedder)
    assert hits and hits[0]["name"] == "authenticate_user"
    assert retrieve("   ", k=5, collection=col, embedder=embedder) == []
    assert retrieve("auth", k=0, collection=col, embedder=embedder) == []

    # Default force=False skips re-indexing when collection already has chunks
    skipped = index_codebase(str(sub_a), collection=col, embedder=embedder)
    assert skipped.count() == 3

    # Remove legacy_token from auth/service.py and force re-index ONLY auth subdir
    auth_file.write_text("def authenticate_user():\n    return 'auth login'\n", encoding="utf-8")
    index_codebase(str(sub_a), force=True, collection=col, embedder=embedder)

    remaining_names = {m["name"] for m in (col.get(include=["metadatas"])["metadatas"] or []) if m}
    assert remaining_names == {"authenticate_user", "charge_invoice"}

    # Ensure show_index runs cleanly without errors
    show_index(col)


def test_retrieve_handles_none_metadata(tmp_path: Path):
    client = chromadb.PersistentClient(path=str(tmp_path / ".chromadb"))
    col = client.get_or_create_collection("none_meta_col")
    embedder = _DeterministicEmbedder()
    col.upsert(ids=["h1"], embeddings=[embedder.embed_query("config")], documents=["config test"])

    hits = retrieve("config", k=5, collection=col, embedder=embedder)
    assert len(hits) == 1
    assert hits[0]["content"] == "config test"
    assert hits[0]["source"] == ""
