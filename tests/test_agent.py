from types import SimpleNamespace

from educosys_claude.agent import orchestrator, tools


def test_search_codebase_formats_results_and_handles_empty(monkeypatch):
    assert tools.search_codebase.invoke({"query": "   "}) == "No relevant code found."

    monkeypatch.setattr(tools, "get_retriever", lambda: (lambda query, k=5: []))
    assert tools.search_codebase.invoke({"query": "missing"}) == "No relevant code found."

    monkeypatch.setattr(
        tools,
        "get_retriever",
        lambda: (
            lambda query, k=5: [
                {
                    "source": "app.py",
                    "start_line": 1,
                    "end_line": 4,
                    "type": "function",
                    "name": "hello",
                    "content": "def hello():\n    return 1",
                    "distance": 0.12,
                }
            ]
        ),
    )
    out = tools.search_codebase.invoke({"query": "hello"})
    assert "File: app.py (lines 1-4)" in out
    assert "Type: function - hello" in out
    assert "def hello():" in out


def test_orchestrator_extract_text_and_handle_query():
    assert orchestrator._extract_text("plain text") == "plain text"
    assert orchestrator._extract_text([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]) == "one\ntwo"
    assert orchestrator.handle_query("   ") == "Please enter a valid question."

    class _FakeAgent:
        def invoke(self, payload):
            msg = payload["messages"][0]["content"]
            return {"messages": [SimpleNamespace(content=f"Answered: {msg}")]}

    assert orchestrator.handle_query("explain main", agent=_FakeAgent()) == "Answered: explain main"
