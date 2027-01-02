import asyncio
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.tools import StructuredTool

from code_assistant.agent import factory, orchestrator, tools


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

    agent = asyncio.run(
        factory.build_agent(
            _DummyModel(messages=iter([])),
            use_memory=False,
            summarize=False,
            include_mcp=False,
        )
    )
    tools_node = agent.nodes["tools"]
    registered = set(tools_node.bound._tools_by_name.keys())
    assert {
        "search_codebase",
        "grep_search",
        "glob_files",
        "run_command",
        "run_in_directory",
        "read_file",
        "edit_file",
        "write_file",
        "append_file",
        "delete_file",
        "list_directory",
        "file_exists",
        "search_exact",
        "query_code_graph",
        "list_files",
        "load_skill",
    } <= registered


def test_build_agent_registers_mcp_tools_and_handles_offline_failure(monkeypatch):
    class _DummyModel(GenericFakeChatModel):
        def bind_tools(self, tools_seq, **kwargs):
            return self

    async def fake_mcp_action(repo: str) -> str:
        return f"files:{repo}"

    mcp_tool = StructuredTool.from_function(
        coroutine=fake_mcp_action,
        name="github_list_files",
        description="List files in a GitHub repository",
    )

    async def _return_tools():
        return [mcp_tool]

    monkeypatch.setattr(factory, "get_mcp_tools", _return_tools)
    agent = asyncio.run(factory.build_agent(_DummyModel(messages=iter([])), use_memory=False, summarize=False))
    registered = set(agent.nodes["tools"].bound._tools_by_name.keys())
    assert "github_list_files" in registered
    assert "search_codebase" in registered

    async def _fail_mcp():
        raise ConnectionError("GitHub MCP server offline")

    monkeypatch.setattr(factory, "get_mcp_tools", _fail_mcp)
    fallback_agent = asyncio.run(factory.build_agent(_DummyModel(messages=iter([])), use_memory=False, summarize=False))
    fallback_registered = set(fallback_agent.nodes["tools"].bound._tools_by_name.keys())
    assert "search_codebase" in fallback_registered
    assert "github_list_files" not in fallback_registered


def test_build_agent_attaches_model_and_browser_tool_call_limits():
    from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware

    class _DummyModel(GenericFakeChatModel):
        def bind_tools(self, tools_seq, **kwargs):
            return self

    async def _noop(**kwargs) -> str:
        return "ok"

    browser_tools = [
        StructuredTool.from_function(coroutine=_noop, name="browser_navigate", description="Navigate"),
        StructuredTool.from_function(coroutine=_noop, name="browser_snapshot", description="Snapshot"),
        StructuredTool.from_function(coroutine=_noop, name="browser_click", description="Click"),
    ]
    mw = factory._build_default_middleware(
        _DummyModel(messages=iter([])),
        browser_tools,
        summarize=False,
    )
    model_limits = [m for m in mw if isinstance(m, ModelCallLimitMiddleware)]
    tool_limits = [m for m in mw if isinstance(m, ToolCallLimitMiddleware)]
    assert len(model_limits) == 1
    assert model_limits[0].run_limit == 15
    assert model_limits[0].exit_behavior == "end"
    assert {m.tool_name for m in tool_limits} == {"browser_navigate", "browser_snapshot", "browser_click"}
    assert all(m.run_limit == 5 and m.exit_behavior == "end" for m in tool_limits)

    agent = asyncio.run(
        factory.build_agent(
            _DummyModel(messages=iter([])),
            use_memory=False,
            summarize=False,
            mcp_tools=browser_tools,
        )
    )
    registered = set(agent.nodes["tools"].bound._tools_by_name.keys())
    assert {"browser_navigate", "browser_snapshot", "browser_click"} <= registered


def test_build_agent_injects_tier1_skills_prompt(tmp_path, monkeypatch):
    from code_assistant.skills import skill_tools

    skill_dir = tmp_path / ".code_assistant" / "skills" / "debug_helper"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: debug_helper\n"
        "description: Diagnose Python runtime tracebacks\n"
        "when_to_use: traceback, exception\n"
        "---\n"
        "SECRET_BODY_STEP_123",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(skill_tools.config, "skills", {"skills_dir": ".code_assistant/skills"})
    skill_tools.reset_registry()

    captured: dict[str, object] = {}
    real_create_agent = factory.create_agent

    def spy_create_agent(model, *, tools, system_prompt, checkpointer, middleware):
        captured["system_prompt"] = system_prompt
        captured["tool_names"] = {getattr(t, "name", None) for t in tools}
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

    try:
        asyncio.run(
            factory.build_agent(
                _DummyModel(messages=iter([])),
                use_memory=False,
                summarize=False,
                include_mcp=False,
            )
        )
        prompt_sent = str(captured["system_prompt"])
        assert "=== Available Skills ===" in prompt_sent
        assert "- debug_helper: Diagnose Python runtime tracebacks" in prompt_sent
        assert "SECRET_BODY_STEP_123" not in prompt_sent
        assert "load_skill" in captured["tool_names"]
    finally:
        skill_tools.reset_registry()


def test_build_agent_dedupes_overlapping_mcp_tool_names(monkeypatch):
    class _DummyModel(GenericFakeChatModel):
        def bind_tools(self, tools_seq, **kwargs):
            return self

    async def _noop(**kwargs) -> str:
        return "ok"

    mcp_tools = [
        StructuredTool.from_function(coroutine=_noop, name="read_file", description="Duplicate MCP read"),
        StructuredTool.from_function(coroutine=_noop, name="edit_file", description="MCP line editor"),
        StructuredTool.from_function(coroutine=_noop, name="directory_tree", description="MCP tree viewer"),
    ]
    captured: dict[str, list[object]] = {}
    real_create_agent = factory.create_agent

    def spy_create_agent(model, *, tools, system_prompt, checkpointer, middleware):
        captured["tools"] = list(tools)
        return real_create_agent(
            model,
            tools=tools,
            system_prompt=system_prompt,
            checkpointer=checkpointer,
            middleware=middleware,
        )

    monkeypatch.setattr(factory, "create_agent", spy_create_agent)
    asyncio.run(
        factory.build_agent(
            _DummyModel(messages=iter([])),
            use_memory=False,
            summarize=False,
            mcp_tools=mcp_tools,
        )
    )

    tool_names = [getattr(t, "name", None) for t in captured["tools"]]
    assert tool_names.count("read_file") == 1
    assert {"edit_file", "directory_tree"} <= set(tool_names)
