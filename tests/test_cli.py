from pathlib import Path
from types import SimpleNamespace

from educosys_claude import main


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
