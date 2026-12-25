from pathlib import Path
from typing import Any

from educosys_claude.context.indexers import lexical_es as es_indexer
from educosys_claude.context.retrievers import lexical_es as es_retriever


class _FakeIndicesClient:
    def __init__(self, store: dict[str, dict[str, dict[str, Any]]]) -> None:
        self._store = store

    def exists(self, *, index: str) -> bool:
        return index in self._store

    def create(self, *, index: str, mappings=None) -> dict[str, Any]:
        self._store.setdefault(index, {})
        return {"acknowledged": True}

    def delete(self, *, index: str) -> dict[str, Any]:
        self._store.pop(index, None)
        return {"acknowledged": True}


class _FakeESClient:
    def __init__(self) -> None:
        self._store: dict[str, dict[str, dict[str, Any]]] = {}
        self.indices = _FakeIndicesClient(self._store)

    def count(self, *, index: str) -> dict[str, int]:
        return {"count": len(self._store.get(index, {}))}

    def bulk(self, *, operations: list[dict[str, Any]], refresh: str | None = None) -> dict[str, Any]:
        for pos in range(0, len(operations), 2):
            meta = operations[pos]["index"]
            doc = operations[pos + 1]
            self._store.setdefault(meta["_index"], {})[meta["_id"]] = doc
        return {"errors": False}

    def search(self, *, index: str, query: dict[str, Any], size: int = 5) -> dict[str, Any]:
        terms = query["multi_match"]["query"].lower().split()
        docs = list(self._store.get(index, {}).values())
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in docs:
            haystack = f"{doc['name']} {doc['source']} {doc['content']}".lower()
            score = sum(haystack.count(term) for term in terms)
            if doc["name"].lower() in terms:
                score += 5
            if score > 0:
                scored.append((float(score), doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return {
            "hits": {
                "hits": [{"_score": score, "_source": doc} for score, doc in scored[:size]],
            }
        }


def test_es_index_skip_force_and_retrieve(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.py").write_text("def calculate_tax():\n    return 42\n", encoding="utf-8")
    (repo / "beta.py").write_text("def send_email():\n    return True\n", encoding="utf-8")

    fake_es = _FakeESClient()
    indexed = es_indexer.index_codebase(str(repo), client=fake_es, index_name="test_es")
    assert indexed == 2

    hits = es_retriever.retrieve("calculate_tax", k=3, client=fake_es, index_name="test_es")
    assert len(hits) == 1
    assert hits[0]["name"] == "calculate_tax"
    assert es_retriever.retrieve("  ", k=5, client=fake_es, index_name="test_es") == []
    assert es_retriever.retrieve("calculate_tax", k=0, client=fake_es, index_name="test_es") == []

    # Add third file: force=False skips rebuild, force=True indexes new file
    (repo / "gamma.py").write_text("def audit_log():\n    return 'ok'\n", encoding="utf-8")
    assert es_indexer.index_codebase(str(repo), force=False, client=fake_es, index_name="test_es") == 2
    assert es_indexer.index_codebase(str(repo), force=True, client=fake_es, index_name="test_es") == 3


def test_es_retrieve_handles_missing_index_or_offline_client():
    fake_es = _FakeESClient()
    assert es_retriever.retrieve("anything", client=fake_es, index_name="missing") == []

    class _BrokenESClient:
        @property
        def indices(self):
            raise ConnectionError("ES down")

    assert es_retriever.retrieve("anything", client=_BrokenESClient(), index_name="x") == []
