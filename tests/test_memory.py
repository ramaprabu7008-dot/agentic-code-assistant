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


def test_sqlite_checkpointer_persists_history_across_restarts(tmp_path: Path):
    db_path = str(tmp_path / ".memory" / "memory.db")

    # Turn 1 with first agent instance
    llm_1 = _ToolBindingFakeModel(messages=iter([AIMessage(content="Hello Ramaprabu!")]))
    agent_1 = factory.build_agent(llm_1, checkpointer=short_term.get_checkpointer(db_path))
    reply_1 = orchestrator.handle_query("My name is Ramaprabu", "thread-alpha", agent=agent_1)
    assert reply_1 == "Hello Ramaprabu!"
    agent_1.checkpointer.conn.close()

    # Turn 2 with a brand-new checkpointer + agent reading the same SQLite DB & thread_id
    checkpointer_2 = short_term.get_checkpointer(db_path)
    llm_2 = _ToolBindingFakeModel(messages=iter([AIMessage(content="Your name is Ramaprabu.")]))
    agent_2 = factory.build_agent(llm_2, checkpointer=checkpointer_2)
    reply_2 = orchestrator.handle_query("What is my name?", "thread-alpha", agent=agent_2)
    assert reply_2 == "Your name is Ramaprabu."

    # Verify stored state contains BOTH turns under thread-alpha, and is empty under thread-beta
    state_alpha = agent_2.get_state({"configurable": {"thread_id": "thread-alpha"}})
    contents = [m.content for m in state_alpha.values["messages"]]
    assert "My name is Ramaprabu" in contents
    assert "What is my name?" in contents

    state_beta = agent_2.get_state({"configurable": {"thread_id": "thread-beta"}})
    assert state_beta.values == {}
    checkpointer_2.conn.close()
