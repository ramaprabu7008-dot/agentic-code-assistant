import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from code_assistant.agent import factory, orchestrator
from code_assistant.memory import session, short_term


class _ToolBindingFakeModel(GenericFakeChatModel):
    """Fake chat model supporting bind_tools for offline create_agent persistence tests."""

    def bind_tools(self, tools, **kwargs):
        return self


class _ScriptedToolModel(BaseChatModel):
    """Minimal chat model preserving tool_calls across sync and async execution."""

    responses: Iterator[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=next(self.responses))])

    def bind_tools(self, tools, **kwargs):
        return self


def test_session_lifecycle_persists_across_calls(tmp_path: Path, monkeypatch):
    db_file = tmp_path / ".memory" / "memory.db"
    monkeypatch.setitem(session.config["memory"], "db_path", str(db_file))

    first = session.get_current_session()
    assert first
    assert session.get_current_session() == first

    second = session.new_session()
    assert second != first
    assert session.get_current_session() == second

    switched = session.switch_session("sprint-42")
    assert switched == "sprint-42"
    assert session.get_current_session() == "sprint-42"

    with pytest.raises(ValueError, match="Session ID cannot be empty"):
        session.switch_session("   ")


def test_sqlite_checkpointer_history_and_summarization(tmp_path: Path):
    db_path = str(tmp_path / ".memory" / "memory.db")
    assert short_term.get_session_history("missing-thread", db_path=db_path) == []

    # Verify default summarization middleware config values
    mw_default = short_term.get_summarization_middleware(llm=_ToolBindingFakeModel(messages=iter([])))
    assert mw_default.trigger == ("tokens", 4000)
    assert mw_default.keep == ("messages", 20)

    # Turn 1 with first agent instance
    llm_1 = _ToolBindingFakeModel(messages=iter([AIMessage(content="Hello Ramaprabu!")]))
    agent_1 = asyncio.run(
        factory.build_agent(
            llm_1,
            checkpointer=short_term.get_checkpointer(db_path),
            summarize=False,
            include_mcp=False,
        )
    )
    reply_1 = orchestrator.handle_query("My name is Ramaprabu", "thread-alpha", agent=agent_1)
    assert reply_1 == "Hello Ramaprabu!"
    agent_1.checkpointer.conn.close()

    # Turn 2 with a brand-new checkpointer + agent reading the same SQLite DB & thread_id
    checkpointer_2 = short_term.get_checkpointer(db_path)
    llm_2 = _ToolBindingFakeModel(messages=iter([AIMessage(content="Your name is Ramaprabu.")]))
    agent_2 = asyncio.run(
        factory.build_agent(
            llm_2,
            checkpointer=checkpointer_2,
            summarize=False,
            include_mcp=False,
        )
    )
    reply_2 = orchestrator.handle_query("What is my name?", "thread-alpha", agent=agent_2)
    assert reply_2 == "Your name is Ramaprabu."
    checkpointer_2.conn.close()

    history = short_term.get_session_history("thread-alpha", db_path=db_path)
    assert [item["role"] for item in history] == ["user", "assistant", "user", "assistant"]
    assert history[0]["content"] == "My name is Ramaprabu"
    assert history[3]["content"] == "Your name is Ramaprabu."

    # Verify SummarizationMiddleware compresses older turns when token threshold is exceeded
    summ_model = _ToolBindingFakeModel(
        messages=iter(
            [
                AIMessage(content="First long answer preserved cleanly."),
                AIMessage(content="Summary of older chat."),
                AIMessage(content="Second answer after summary."),
            ]
        )
    )
    mw_compact = short_term.get_summarization_middleware(
        llm=summ_model,
        trigger_tokens=15,
        keep_messages=1,
    )
    cp_compact = short_term.get_checkpointer(str(tmp_path / ".memory" / "summ.db"))
    agent_compact = asyncio.run(
        factory.build_agent(
            summ_model,
            checkpointer=cp_compact,
            middleware=[mw_compact],
            include_mcp=False,
        )
    )
    orchestrator.handle_query("Long initial prompt about architecture and design " * 3, "sum-1", agent=agent_compact)
    out = orchestrator.handle_query("Second follow up question", "sum-1", agent=agent_compact)
    assert out == "Second answer after summary."

    saved = short_term.get_session_history("sum-1", db_path=str(tmp_path / ".memory" / "summ.db"))
    assert any("Summary of older chat." in str(item["content"]) for item in saved)
    cp_compact.conn.close()


def test_async_checkpointer_executes_coroutine_only_mcp_tool(tmp_path: Path):
    db_path = str(tmp_path / ".memory" / "async_mcp.db")
    called = {"count": 0}

    async def fake_remote_lookup(repo: str) -> str:
        called["count"] += 1
        return f"README.md in {repo}"

    mcp_tool = StructuredTool.from_function(
        coroutine=fake_remote_lookup,
        name="list_repo_files",
        description="List files in repository",
    )

    llm = _ScriptedToolModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "list_repo_files",
                            "args": {"repo": "ramaprabu7008-dot/agentic-code-assistant"},
                            "id": "call_mcp_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Found README.md in ramaprabu7008-dot/agentic-code-assistant."),
            ]
        )
    )

    async def _run():
        async with short_term.open_async_checkpointer(db_path=db_path) as checkpointer:
            agent = await factory.build_agent(
                llm,
                checkpointer=checkpointer,
                summarize=False,
                mcp_tools=[mcp_tool],
            )
            tokens = [token async for token in orchestrator.astream_query("Check repo files", "mcp-1", agent=agent)]
            return "".join(tokens)

    answer = asyncio.run(_run())
    assert "Found README.md" in answer
    assert called["count"] == 1

    saved = short_term.get_session_history("mcp-1", db_path=db_path)
    assert any("README.md in ramaprabu7008-dot/agentic-code-assistant" in str(item["content"]) for item in saved)
