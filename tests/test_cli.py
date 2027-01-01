from pathlib import Path
from types import SimpleNamespace

from code_assistant import main


def test_cli_bad_directory_returns_nonzero(tmp_path: Path):
    code = main.run([str(tmp_path / "does_not_exist")])
    assert code == 1


def test_cli_empty_ask_returns_nonzero(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), SimpleNamespace(count=lambda: 0), "sess-1"))
    monkeypatch.setattr(main, "build_agent", lambda llm=None: object())

    assert main.run(["--ask", "   "]) == 1


def test_cli_repl_help_status_and_eof_exit(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_col = SimpleNamespace(count=lambda: 3)
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), fake_col, "sess-1"))
    monkeypatch.setattr(main, "build_agent", lambda llm=None: object())

    commands = iter(["/help", "/status"])

    def _fake_prompt(_prompt):
        try:
            return next(commands)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr(main.Prompt, "ask", _fake_prompt)
    assert main.run([]) == 0


def test_format_runtime_error_distinguishes_qdrant_and_ollama(monkeypatch):
    from qdrant_client.http.exceptions import ResponseHandlingException

    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    qdrant_exc = ResponseHandlingException(
        OSError("[WinError 10061] No connection could be made because the target machine actively refused it")
    )
    formatted_qdrant = main._format_runtime_error(qdrant_exc)
    assert "Docker Qdrant" in formatted_qdrant
    assert "http://localhost:6333" in formatted_qdrant
    assert "model provider" not in formatted_qdrant

    ollama_exc = ConnectionRefusedError("Failed to connect to http://localhost:11434")
    formatted_ollama = main._format_runtime_error(ollama_exc)
    assert "model provider" in formatted_ollama

    generic_exc = ConnectionRefusedError("[WinError 10061] actively refused")
    formatted_generic = main._format_runtime_error(generic_exc)
    assert "check_services" in formatted_generic

    missing_model_exc = RuntimeError("model 'qwen2.5:3b' not found (status code: 404)")
    formatted_missing = main._format_runtime_error(missing_model_exc)
    assert "ollama pull" in formatted_missing
    assert "model provider" not in formatted_missing


def test_cli_async_build_agent_and_astream_ask(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(main.config["memory"], "db_path", str(tmp_path / ".memory" / "cli_async.db"))
    fake_col = SimpleNamespace(count=lambda: 1)
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), fake_col, "sess-async"))

    async def fake_async_build_agent(llm=None, checkpointer=None):
        assert checkpointer is not None
        return SimpleNamespace(tag="async-agent")

    async def fake_astream_query(question, thread_id="default", agent=None):
        assert agent.tag == "async-agent"
        assert thread_id == "sess-async"
        yield f"Answer:{question}"

    monkeypatch.setattr(main, "build_agent", fake_async_build_agent)
    monkeypatch.setattr(main, "astream_query", fake_astream_query)

    assert main.run(["--ask", "check mcp"]) == 0
    assert "Answer:check mcp" in capsys.readouterr().out
    assert (tmp_path / ".memory" / "cli_async.db").exists()


def test_cli_no_mcp_flag_forwarded_to_build_agent(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(main.config["memory"], "db_path", str(tmp_path / ".memory" / "cli_nomcp.db"))
    fake_col = SimpleNamespace(count=lambda: 1)
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), fake_col, "sess-nomcp"))

    captured: dict[str, object] = {}

    async def fake_async_build_agent(llm=None, checkpointer=None, include_mcp=True):
        captured["include_mcp"] = include_mcp
        return SimpleNamespace()

    async def fake_astream_query(question, thread_id="default", agent=None):
        yield "ok"

    monkeypatch.setattr(main, "build_agent", fake_async_build_agent)
    monkeypatch.setattr(main, "astream_query", fake_astream_query)

    assert main.run(["--no-mcp", "--ask", "hi"]) == 0
    assert captured["include_mcp"] is False
