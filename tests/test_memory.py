from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from educosys_claude.agent import factory, orchestrator
from educosys_claude.memory import session, short_term


class _ToolBindingFakeModel(GenericFakeChatModel):
    """Fake chat model supporting bind_tools for offline create_agent persistence tests."""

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
    agent_1 = factory.build_agent(
        llm_1,
        checkpointer=short_term.get_checkpointer(db_path),
        summarize=False,
    )
    reply_1 = orchestrator.handle_query("My name is Ramaprabu", "thread-alpha", agent=agent_1)
    assert reply_1 == "Hello Ramaprabu!"
    agent_1.checkpointer.conn.close()

    # Turn 2 with a brand-new checkpointer + agent reading the same SQLite DB & thread_id
    checkpointer_2 = short_term.get_checkpointer(db_path)
    llm_2 = _ToolBindingFakeModel(messages=iter([AIMessage(content="Your name is Ramaprabu.")]))
    agent_2 = factory.build_agent(llm_2, checkpointer=checkpointer_2, summarize=False)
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
    agent_compact = factory.build_agent(summ_model, checkpointer=cp_compact, middleware=[mw_compact])
    orchestrator.handle_query("Long initial prompt about architecture and design " * 3, "sum-1", agent=agent_compact)
    out = orchestrator.handle_query("Second follow up question", "sum-1", agent=agent_compact)
    assert out == "Second answer after summary."

    saved = short_term.get_session_history("sum-1", db_path=str(tmp_path / ".memory" / "summ.db"))
    assert any("Summary of older chat." in str(item["content"]) for item in saved)
    cp_compact.conn.close()
