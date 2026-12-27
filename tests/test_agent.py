from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from educosys_claude.agent import factory, orchestrator, tools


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


def test_build_agent_registers_all_tools():
    class _DummyModel(GenericFakeChatModel):
        def bind_tools(self, tools_seq, **kwargs):
            return self

    agent = factory.build_agent(_DummyModel(messages=iter([])), use_memory=False, summarize=False)
    tools_node = agent.nodes["tools"]
    registered = set(tools_node.bound._tools_by_name.keys())
    assert {
        "search_codebase",
        "run_command",
        "run_in_directory",
        "read_file",
        "write_file",
        "append_file",
        "delete_file",
        "list_directory",
        "file_exists",
        "search_exact",
        "query_code_graph",
        "list_files",
    } <= registered
