import asyncio
from pathlib import Path
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from code_assistant import main
from code_assistant.agent import factory, orchestrator, tools


def test_list_and_read_files_workspace_scoped(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "app.py"
    src.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    listed = tools.list_files.invoke({"directory": "."})
    assert "app.py" in listed

    content = tools.read_file.invoke({"filepath": "app.py", "start_line": 2, "end_line": 3})
    assert "lines 2-3 of 4" in content
    assert "   2 | line2" in content
    assert "   3 | line3" in content
    assert "line1" not in content

    # Path traversal outside workspace must be blocked
    assert "Access denied" in tools.list_files.invoke({"directory": ".."})
    assert "Access denied" in tools.read_file.invoke({"filepath": "../secret.txt"})
    # Remote GitHub URIs should redirect the LLM to GitHub MCP tools
    assert "get_file_contents" in tools.list_files.invoke({"directory": "github://user/repo"})


def test_search_exact_and_query_code_graph_tools(monkeypatch):
    monkeypatch.setattr(
        tools,
        "retrieve_lexical",
        lambda query, k=5: [
            {
                "source": "mod.py",
                "start_line": 10,
                "end_line": 15,
                "type": "function",
                "name": "exact_fn",
                "content": "def exact_fn(): pass",
                "score": 4.5,
            }
        ],
    )
    es_out = tools.search_exact.invoke({"query": "exact_fn"})
    assert "exact_fn" in es_out
    assert "mod.py" in es_out

    monkeypatch.setattr(
        tools,
        "retrieve_relations",
        lambda target: {
            "symbols": [
                {
                    "name": "run_job",
                    "type": "function",
                    "source": "worker.py",
                    "start_line": 1,
                    "end_line": 8,
                    "calls": ["save_result"],
                    "called_by": ["main"],
                }
            ],
            "files": [
                {
                    "path": "worker.py",
                    "imports": ["db.py"],
                    "imported_by": ["cli.py"],
                    "defines": ["run_job"],
                }
            ],
        },
    )
    graph_out = tools.query_code_graph.invoke({"symbol_or_file": "run_job"})
    assert "Symbol: run_job" in graph_out
    assert "Calls    : save_result" in graph_out
    assert "Imported by: cli.py" in graph_out


def test_stream_query_filters_tool_messages():
    class _StreamingFakeAgent:
        def stream(self, payload, config=None, stream_mode="messages"):
            yield (AIMessageChunk(content="Hello "), {"langgraph_node": "model"})
            yield (ToolMessage(content="raw tool noise", tool_call_id="t1"), {"langgraph_node": "tools"})
            yield (AIMessageChunk(content="world!"), {"langgraph_node": "model"})

    tokens = list(orchestrator.stream_query("hi", thread_id="s1", agent=_StreamingFakeAgent()))
    assert tokens == ["Hello ", "world!"]


def test_astream_query_filters_tool_messages():
    class _AsyncStreamingFakeAgent:
        async def astream(self, payload, config=None, stream_mode="messages"):
            yield (AIMessageChunk(content="Async "), {"langgraph_node": "model"})
            yield (ToolMessage(content="raw tool noise", tool_call_id="t1"), {"langgraph_node": "tools"})
            yield (AIMessageChunk(content="MCP!"), {"langgraph_node": "model"})

    async def _collect():
        stream = orchestrator.astream_query("hi", thread_id="s1", agent=_AsyncStreamingFakeAgent())
        return [token async for token in stream]

    assert asyncio.run(_collect()) == ["Async ", "MCP!"]


def test_build_agent_attaches_memory_checkpointer(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(factory.get_checkpointer.__globals__["config"]["memory"], "db_path", str(tmp_path / "m.db"))
    fake_llm = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    agent = asyncio.run(factory.build_agent(fake_llm, use_memory=True, include_mcp=False))
    assert agent.checkpointer is not None
    assert (tmp_path / "m.db").exists()
    agent.checkpointer.conn.close()


def test_cli_repl_clear_and_streaming_ask(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(main.config["memory"], "db_path", str(tmp_path / ".memory" / "memory.db"))
    fake_col = SimpleNamespace(count=lambda: 2)
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), fake_col, "initial-sess"))
    monkeypatch.setattr(main, "build_agent", lambda llm=None: object())
    monkeypatch.setattr(main, "stream_query", lambda q, thread_id="default", agent=None: iter([f"Ans({thread_id})"]))

    commands = iter(["/ask hi", "/session", "/new_session", "/switch custom-id-1", "/ask hi again"])

    def _fake_prompt(_prompt):
        try:
            return next(commands)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr(main.Prompt, "ask", _fake_prompt)
    assert main.run([]) == 0
    captured = capsys.readouterr().out
    assert "Current session: initial-sess" in captured
    assert "New session started:" in captured
    assert "Switched to session: custom-id-1" in captured
    assert "Ans(custom-id-1)" in captured
