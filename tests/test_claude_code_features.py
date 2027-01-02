import asyncio
from pathlib import Path
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from code_assistant import main
from code_assistant.agent import factory, orchestrator, tools
from code_assistant.context import project_instructions
from tests.test_hitl import _ScriptedToolModel


def test_glob_files_and_grep_search_tools(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "app.py").write_text("def greet_user():\n    return 'hi'\n", encoding="utf-8")
    (src / "notes.md").write_text("# App Notes\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "ignored.py").write_text("def greet_user(): pass\n", encoding="utf-8")

    py_files = tools.glob_files.invoke({"pattern": "**/*.py"})
    assert "src/app.py" in py_files
    assert "notes.md" not in py_files
    assert ".git/ignored.py" not in py_files

    matches = tools.grep_search.invoke({"pattern": "def greet_\\w+", "file_glob": "*.py"})
    assert "src/app.py:1: def greet_user():" in matches
    assert ".git/ignored.py" not in matches

    assert "Access denied" in tools.glob_files.invoke({"pattern": "*.py", "directory": ".."})
    assert "Access denied" in tools.grep_search.invoke({"pattern": "hi", "directory": ".."})


def test_project_instructions_loader_init_and_prompt_injection(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert project_instructions.load_project_instructions(tmp_path) == ""

    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    created_path, created = project_instructions.generate_project_instructions(tmp_path)
    assert created is True
    assert created_path == (tmp_path / "CLAUDE.md").resolve()
    assert "poetry run pytest -v" in created_path.read_text(encoding="utf-8")

    # Second call without overwrite preserves existing CLAUDE.md
    _, created_again = project_instructions.generate_project_instructions(tmp_path)
    assert created_again is False

    loaded = project_instructions.load_project_instructions(tmp_path)
    assert "=== Project Instructions ===" in loaded
    assert "poetry run pytest -v" in loaded

    captured: dict[str, object] = {}
    real_create_agent = factory.create_agent

    def spy_create_agent(model, *, tools, system_prompt, checkpointer, middleware):
        captured["system_prompt"] = system_prompt
        return real_create_agent(
            model,
            tools=tools,
            system_prompt=system_prompt,
            checkpointer=checkpointer,
            middleware=middleware,
        )

    monkeypatch.setattr(factory, "create_agent", spy_create_agent)

    class _DummyModel(GenericFakeChatModel):
        def bind_tools(self, tools_seq, **kwargs):
            return self

    asyncio.run(
        factory.build_agent(
            _DummyModel(messages=iter([])),
            use_memory=False,
            summarize=False,
            include_mcp=False,
        )
    )
    assert "=== Project Instructions ===" in str(captured["system_prompt"])


def test_astream_query_emits_live_tool_call_events():
    @tool
    def ping(target: str) -> str:
        """Ping target"""
        return f"pong:{target}"

    llm = _ScriptedToolModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "ping", "args": {"target": "db"}, "id": "tc_1", "type": "tool_call"}
                    ],
                ),
                AIMessage(content="Database responded."),
            ]
        )
    )
    compiled = factory.create_agent(llm, tools=[ping], checkpointer=InMemorySaver())
    observed: list[tuple[str, dict]] = []

    async def _run():
        return [
            tok
            async for tok in orchestrator.astream_query(
                "ping db",
                thread_id="tool-cb-1",
                agent=compiled,
                on_tool_call=lambda name, args: observed.append((name, args)),
            )
        ]

    output = "".join(asyncio.run(_run()))
    assert "Database responded." in output
    assert observed == [("ping", {"target": "db"})]


def test_cli_direct_chat_init_skills_tools_and_diff_panel(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(main.config["memory"], "db_path", str(tmp_path / ".memory" / "cc_cli.db"))
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), SimpleNamespace(count=lambda: 2), "sess-cc"))

    @tool
    def delete_file(file_path: str) -> str:
        """Delete file."""
        return file_path

    fake_agent = SimpleNamespace(
        nodes={"tools": SimpleNamespace(bound=SimpleNamespace(_tools_by_name={"delete_file": delete_file}))}
    )

    async def fake_build_agent(*_args, **_kwargs):
        return fake_agent

    seen_questions: list[str] = []

    async def fake_astream_query(question, thread_id="default", agent=None, approval_handler=None, on_tool_call=None):
        seen_questions.append(question)
        if on_tool_call:
            on_tool_call("grep_search", {"pattern": "hello"})
        yield f"Reply({question})"

    monkeypatch.setattr(main, "build_agent", fake_build_agent)
    monkeypatch.setattr(main, "astream_query", fake_astream_query)

    commands = iter(["explain this repo directly", "/init", "/skills", "/tools", "/status"])

    def _fake_prompt(_prompt):
        try:
            return next(commands)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr(main.Prompt, "ask", _fake_prompt)
    assert main.run(["--no-mcp"]) == 0
    out = capsys.readouterr().out
    assert seen_questions == ["explain this repo directly"]
    assert "Reply(explain this repo directly)" in out
    assert (tmp_path / "CLAUDE.md").is_file()
    assert "Registered Tools" in out
    assert "HITL" in out

    diff_body = main._format_hitl_body(
        "edit_file",
        {"file_path": "app.py", "old_text": "x = 1", "new_text": "x = 2"},
    )
    assert "-x = 1" in diff_body
    assert "+x = 2" in diff_body
