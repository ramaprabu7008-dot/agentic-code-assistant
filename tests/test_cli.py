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
