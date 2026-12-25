from pathlib import Path
from typing import Any

from educosys_claude.context.indexers import graph_neo4j as graph_indexer
from educosys_claude.context.retrievers import graph_neo4j as graph_retriever


class _FakeRecord(dict):
    pass


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = [_FakeRecord(r) for r in rows]

    def single(self):
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _FakeSession:
    def __init__(self, calls_log: list[str], existing_files: int = 0) -> None:
        self._calls_log = calls_log
        self._existing_files = existing_files

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query: str, **params) -> _FakeResult:
        self._calls_log.append(query)
        if "RETURN count(f)" in query:
            return _FakeResult([{"cnt": self._existing_files}])
        if "RETURN count(s)" in query:
            return _FakeResult([{"cnt": self._existing_files * 2}])
        if "MATCH (s:Symbol)" in query:
            return _FakeResult(
                [
                    {
                        "name": "run_pipeline",
                        "type": "function",
                        "source": "app.py",
                        "start_line": 3,
                        "end_line": 6,
                        "calls": ["helper_task"],
                        "called_by": [],
                    }
                ]
            )
        if "MATCH (f:File)" in query:
            return _FakeResult(
                [
                    {
                        "path": "app.py",
                        "imports": ["helpers.py"],
                        "imported_by": [],
                        "defines": ["run_pipeline"],
                    }
                ]
            )
        return _FakeResult([])


class _FakeDriver:
    def __init__(self, existing_files: int = 0) -> None:
        self.queries: list[str] = []
        self._existing_files = existing_files

    def session(self):
        return _FakeSession(self.queries, existing_files=self._existing_files)

    def close(self) -> None:
        pass


def test_extract_code_graph_captures_imports_and_calls(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helpers.py").write_text("def helper_task():\n    return 1\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "from pkg.helpers import helper_task\n\ndef run_pipeline():\n    return helper_task()\n",
        encoding="utf-8",
    )

    graph = graph_indexer.extract_code_graph(str(tmp_path))
    file_paths = {f["path"] for f in graph["files"]}
    assert {"app.py", "pkg/helpers.py", "pkg/__init__.py"} <= file_paths

    import_pairs = {(e["source_file"], e["target_file"]) for e in graph["imports"]}
    assert ("app.py", "pkg/helpers.py") in import_pairs

    call_pairs = {(c["caller_name"], c["callee_name"]) for c in graph["calls"]}
    assert ("run_pipeline", "helper_task") in call_pairs


def test_graph_index_skip_force_and_retrieve(tmp_path: Path):
    (tmp_path / "app.py").write_text("def hello():\n    return 1\n", encoding="utf-8")

    # Skip when already populated and force=False
    existing_driver = _FakeDriver(existing_files=3)
    counts_skipped = graph_indexer.index_codebase(str(tmp_path), force=False, driver=existing_driver)
    assert counts_skipped["files"] == 3
    assert not any("DETACH DELETE" in q for q in existing_driver.queries)

    # Rebuild when force=True
    fresh_driver = _FakeDriver(existing_files=3)
    counts_rebuilt = graph_indexer.index_codebase(str(tmp_path), force=True, driver=fresh_driver)
    assert counts_rebuilt["files"] == 1
    assert counts_rebuilt["symbols"] == 1
    assert any("DETACH DELETE" in q for q in fresh_driver.queries)

    rels = graph_retriever.retrieve_relations("run_pipeline", driver=fresh_driver)
    assert rels["symbols"][0]["name"] == "run_pipeline"
    assert rels["files"][0]["imports"] == ["helpers.py"]
    assert graph_retriever.retrieve_relations("   ", driver=fresh_driver) == {}


def test_graph_retrieve_handles_offline_driver():
    class _BrokenDriver:
        def session(self):
            raise ConnectionError("Neo4j unreachable")

    assert graph_retriever.retrieve_relations("hello", driver=_BrokenDriver()) == {}
