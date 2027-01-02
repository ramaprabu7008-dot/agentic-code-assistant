import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from code_assistant import main
from code_assistant.agent import factory, orchestrator


class _ScriptedToolModel(BaseChatModel):
    responses: Iterator[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted-hitl-fake"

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


def test_hitl_middleware_attached_when_memory_enabled_and_can_be_disabled():
    llm = _ScriptedToolModel(responses=iter([]))
    gated = factory._build_hitl_middleware({"delete_file", "run_command", "read_file"})
    assert isinstance(gated, HumanInTheLoopMiddleware)
    assert set(gated.interrupt_on.keys()) == {"delete_file", "run_command"}

    mw_enabled = factory._build_default_middleware(llm, [], summarize=False, hitl=True)
    assert not any(isinstance(item, HumanInTheLoopMiddleware) for item in mw_enabled)

    agent_with_hitl = asyncio.run(
        factory.build_agent(
            llm,
            checkpointer=InMemorySaver(),
            summarize=False,
            include_mcp=False,
        )
    )
    assert agent_with_hitl is not None

    agent_no_hitl = asyncio.run(
        factory.build_agent(
            llm,
            checkpointer=InMemorySaver(),
            summarize=False,
            include_mcp=False,
            use_hitl=False,
        )
    )
    assert agent_no_hitl is not None


def test_hitl_approve_reject_edit_and_unattended_safety(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # 1. Approve deletes the target file cleanly during streaming
    victim_approve = tmp_path / "approve_me.txt"
    victim_approve.write_text("bye", encoding="utf-8")
    llm_approve = _ScriptedToolModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "delete_file",
                            "args": {"file_path": str(victim_approve)},
                            "id": "call_del_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Deleted after your approval."),
            ]
        )
    )
    agent_approve = asyncio.run(
        factory.build_agent(llm_approve, checkpointer=InMemorySaver(), summarize=False, include_mcp=False)
    )
    seen_requests: list[dict[str, Any]] = []

    def approve_handler(req: dict[str, Any]) -> list[dict[str, Any]]:
        seen_requests.append(req)
        return [{"type": "approve"}]

    async def _collect_approve():
        return [
            tok
            async for tok in orchestrator.astream_query(
                "delete approve_me.txt",
                thread_id="hitl-approve",
                agent=agent_approve,
                approval_handler=approve_handler,
            )
        ]

    answer = "".join(asyncio.run(_collect_approve()))
    assert "Deleted after your approval." in answer
    assert not victim_approve.exists()
    assert seen_requests[0]["action_requests"][0]["name"] == "delete_file"

    # 2. Reject keeps the file untouched
    victim_reject = tmp_path / "keep_me.txt"
    victim_reject.write_text("important", encoding="utf-8")
    llm_reject = _ScriptedToolModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "delete_file",
                            "args": {"file_path": str(victim_reject)},
                            "id": "call_del_2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Skipped deletion as requested."),
            ]
        )
    )
    agent_reject = asyncio.run(
        factory.build_agent(llm_reject, checkpointer=InMemorySaver(), summarize=False, include_mcp=False)
    )
    rejected_answer = orchestrator.handle_query(
        "delete keep_me.txt",
        thread_id="hitl-reject",
        agent=agent_reject,
        approval_handler=lambda _req: [{"type": "reject", "message": "Do not delete important data."}],
    )
    assert "Skipped deletion" in rejected_answer
    assert victim_reject.exists()

    # 3. Edit replaces tool arguments before execution
    wrong_path = tmp_path / "wrong.txt"
    right_path = tmp_path / "right.txt"
    llm_edit = _ScriptedToolModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": str(wrong_path), "content": "old"},
                            "id": "call_write_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Wrote edited destination."),
            ]
        )
    )
    agent_edit = asyncio.run(
        factory.build_agent(llm_edit, checkpointer=InMemorySaver(), summarize=False, include_mcp=False)
    )
    edit_answer = orchestrator.handle_query(
        "write file",
        thread_id="hitl-edit",
        agent=agent_edit,
        approval_handler=lambda _req: [
            {
                "type": "edit",
                "edited_action": {
                    "name": "write_file",
                    "args": {"file_path": str(right_path), "content": "edited content"},
                },
            }
        ],
    )
    assert "Wrote edited destination." in edit_answer
    assert not wrong_path.exists()
    assert right_path.read_text(encoding="utf-8") == "edited content"

    # 4. Unattended mode (approval_handler=None) never auto-runs gated tools
    victim_safe = tmp_path / "unattended.txt"
    victim_safe.write_text("safe", encoding="utf-8")
    llm_unattended = _ScriptedToolModel(
        responses=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "delete_file",
                            "args": {"file_path": str(victim_safe)},
                            "id": "call_del_3",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Blocked unattended deletion."),
            ]
        )
    )
    agent_unattended = asyncio.run(
        factory.build_agent(llm_unattended, checkpointer=InMemorySaver(), summarize=False, include_mcp=False)
    )
    safe_answer = asyncio.run(
        orchestrator.ahandle_query("delete unattended.txt", thread_id="hitl-safe", agent=agent_unattended)
    )
    assert "Blocked unattended deletion." in safe_answer
    assert victim_safe.exists()


def test_cli_prompt_hitl_approval_and_auto_approve_flag(tmp_path: Path, monkeypatch):
    answers = iter(["y", "e", json.dumps({"file_path": "new.py", "content": "hi"}), "n", "unsafe"])
    monkeypatch.setattr(main.Prompt, "ask", lambda *_args, **_kwargs: next(answers))

    decisions = main._prompt_hitl_approval(
        {
            "action_requests": [
                {"name": "delete_file", "args": {"file_path": "old.py"}},
                {"name": "write_file", "args": {"file_path": "tmp.py", "content": "x"}},
                {"name": "run_command", "args": {"command": "rm -rf /"}},
            ],
            "review_configs": [
                {"action_name": "delete_file", "allowed_decisions": ["approve", "edit", "reject"]},
                {"action_name": "write_file", "allowed_decisions": ["approve", "edit", "reject"]},
                {"action_name": "run_command", "allowed_decisions": ["approve", "edit", "reject"]},
            ],
        }
    )
    assert decisions == [
        {"type": "approve"},
        {"type": "edit", "edited_action": {"name": "write_file", "args": {"file_path": "new.py", "content": "hi"}}},
        {"type": "reject", "message": "unsafe"},
    ]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(main.config["memory"], "db_path", str(tmp_path / ".memory" / "hitl_cli.db"))
    monkeypatch.setattr(main, "initialize", lambda: (object(), object(), SimpleNamespace(count=lambda: 1), "sess-hitl"))

    captured: dict[str, object] = {}

    async def fake_build_agent(llm=None, checkpointer=None, include_mcp=True, use_hitl=None):
        captured["use_hitl"] = use_hitl
        return SimpleNamespace()

    async def fake_astream_query(question, thread_id="default", agent=None, approval_handler=None):
        captured["approval_handler"] = approval_handler
        yield "done"

    monkeypatch.setattr(main, "build_agent", fake_build_agent)
    monkeypatch.setattr(main, "astream_query", fake_astream_query)

    assert main.run(["--auto-approve", "--ask", "run checks"]) == 0
    assert captured["use_hitl"] is False
    assert captured["approval_handler"] is None
