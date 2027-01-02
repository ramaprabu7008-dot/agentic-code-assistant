from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Command

from code_assistant.agent.factory import build_agent
from code_assistant.config import config
from code_assistant.guardrails.policies import check_input_safety, redact_sensitive_text
from code_assistant.mcp.client import open_mcp_tools
from code_assistant.memory.short_term import open_async_checkpointer
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

ApprovalHandler = Callable[[dict[str, Any]], Any]
ToolCallHandler = Callable[[str, dict[str, Any]], Any]


def _prepare_query(question: str) -> tuple[str | None, str | None]:
    """Validate and sanitize user input against configured guardrails before invoking an agent."""
    cleaned = question.strip()
    if not cleaned:
        return None, "Please enter a valid question."

    cfg = config.get("guardrails", {})
    if not isinstance(cfg, dict) or not cfg.get("enabled", True):
        return cleaned, None

    check = check_input_safety(
        cleaned,
        max_chars=int(cfg.get("max_input_chars", 16000)),
        block_injection=bool(cfg.get("block_prompt_injection", True)),
    )
    if not check.allowed:
        logger.warning("Query rejected by input guardrails (%s)", check.category)
        return None, f"Request blocked by security guardrails ({check.category}): {check.reason}"

    if cfg.get("redact_secrets", True):
        cleaned = redact_sensitive_text(cleaned)
    return cleaned, None


def _sanitize_output(text: str) -> str:
    """Redact any secret tokens in agent output when output redaction is enabled."""
    cfg = config.get("guardrails", {})
    if isinstance(cfg, dict) and cfg.get("enabled", True) and cfg.get("redact_secrets", True):
        return redact_sensitive_text(text)
    return text


def _extract_text(content: Any) -> str:
    """Normalize string or block-list AIMessage content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "\n".join(part for part in parts if part)
    return str(content)


def _accepts_config(method: Any) -> bool:
    """Check whether invoke/stream accepts a config keyword argument."""
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "config" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _extract_hitl_payload(raw_interrupts: Any) -> dict[str, Any] | None:
    """Merge pending LangGraph Interrupt payloads into one normalized HITLRequest dict."""
    if not raw_interrupts:
        return None
    items = raw_interrupts if isinstance(raw_interrupts, (list, tuple)) else [raw_interrupts]

    action_requests: list[dict[str, Any]] = []
    review_configs: list[dict[str, Any]] = []
    for item in items:
        value = getattr(item, "value", item)
        if not isinstance(value, dict):
            continue
        if "action_requests" in value:
            action_requests.extend(value.get("action_requests") or [])
            review_configs.extend(value.get("review_configs") or [])
        elif value.get("type") == "tool_approval":
            action_requests.append(
                {
                    "name": value.get("name", ""),
                    "args": value.get("args", {}),
                    "description": value.get("description", ""),
                }
            )
            review_configs.append(
                {
                    "action_name": value.get("name", ""),
                    "allowed_decisions": ["approve", "edit", "reject"],
                }
            )

    if not action_requests:
        return None
    return {"action_requests": action_requests, "review_configs": review_configs}


def _default_reject_decisions(hitl_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Fail closed by rejecting all pending tool calls when no approval handler is available."""
    return [
        {
            "type": "reject",
            "message": "Tool execution requires human approval and no approval handler was provided.",
        }
        for _ in hitl_payload.get("action_requests", [])
    ]


def _normalize_decisions(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, dict) and "decisions" in result:
        return list(result["decisions"])
    if isinstance(result, list):
        return result
    raise TypeError(
        f"approval_handler must return a list of decisions or {{'decisions': [...]}}, got {type(result)!r}"
    )


def _split_stream_item(
    item: Any,
    supports_updates: bool,
    on_tool_call: ToolCallHandler | None = None,
) -> tuple[Any | None, str | None]:
    """Extract (pending_interrupts, text_token) from a sync/async LangGraph stream item."""
    if supports_updates:
        mode, chunk = item
        if mode == "updates":
            if isinstance(chunk, dict):
                if on_tool_call is not None and "model" in chunk and isinstance(chunk["model"], dict):
                    for msg in chunk["model"].get("messages", []):
                        if isinstance(msg, AIMessage) and msg.tool_calls:
                            for call in msg.tool_calls:
                                on_tool_call(str(call.get("name", "")), call.get("args") or {})
                if "__interrupt__" in chunk:
                    return chunk["__interrupt__"], None
            return None, None
        msg_item = chunk
    else:
        msg_item = item

    message = msg_item[0] if isinstance(msg_item, tuple) and msg_item else msg_item
    if not isinstance(message, (AIMessage, AIMessageChunk)):
        return None, None
    text = _extract_text(message.content)
    return None, (text or None)


async def _resolve_decisions(
    hitl_payload: dict[str, Any],
    approval_handler: ApprovalHandler | None,
) -> list[dict[str, Any]]:
    """Invoke approval_handler (sync or async) or safely reject when unattended."""
    if approval_handler is None:
        return _default_reject_decisions(hitl_payload)
    result = approval_handler(hitl_payload)
    if inspect.isawaitable(result):
        result = await result
    return _normalize_decisions(result)


def _resolve_decisions_sync(
    hitl_payload: dict[str, Any],
    approval_handler: ApprovalHandler | None,
) -> list[dict[str, Any]]:
    """Synchronous variant of _resolve_decisions for sync agents like SqliteSaver."""
    if approval_handler is None:
        return _default_reject_decisions(hitl_payload)
    result = approval_handler(hitl_payload)
    if inspect.isawaitable(result):
        result = asyncio.run(result)
    return _normalize_decisions(result)


def _has_checkpointer(agent: Any) -> bool:
    """Return True when agent has an attached checkpointer supporting state inspection."""
    return getattr(agent, "checkpointer", None) is not None


def _invoke_agent_sync(
    active_agent: Any,
    cleaned: str,
    thread_id: str,
    *,
    approval_handler: ApprovalHandler | None = None,
) -> str:
    current_input: Any = {"messages": [{"role": "user", "content": cleaned}]}
    run_config = {"configurable": {"thread_id": thread_id}}

    while True:
        if _accepts_config(active_agent.invoke):
            response = active_agent.invoke(current_input, config=run_config)
        else:
            response = active_agent.invoke(current_input)

        raw_interrupts = response.get("__interrupt__") if isinstance(response, dict) else None
        if not raw_interrupts and hasattr(active_agent, "get_state") and _has_checkpointer(active_agent):
            raw_interrupts = getattr(active_agent.get_state(run_config), "interrupts", None)

        hitl_payload = _extract_hitl_payload(raw_interrupts)
        if not hitl_payload:
            return _extract_text(response["messages"][-1].content)

        decisions = _resolve_decisions_sync(hitl_payload, approval_handler)
        current_input = Command(resume={"decisions": decisions})


async def _invoke_agent_async(
    active_agent: Any,
    cleaned: str,
    thread_id: str,
    *,
    approval_handler: ApprovalHandler | None = None,
) -> str:
    if not hasattr(active_agent, "ainvoke"):
        return _invoke_agent_sync(
            active_agent,
            cleaned,
            thread_id,
            approval_handler=approval_handler,
        )

    current_input: Any = {"messages": [{"role": "user", "content": cleaned}]}
    run_config = {"configurable": {"thread_id": thread_id}}

    while True:
        if _accepts_config(active_agent.ainvoke):
            response = await active_agent.ainvoke(current_input, config=run_config)
        else:
            response = await active_agent.ainvoke(current_input)

        raw_interrupts = response.get("__interrupt__") if isinstance(response, dict) else None
        if not raw_interrupts and hasattr(active_agent, "aget_state") and _has_checkpointer(active_agent):
            state = await active_agent.aget_state(run_config)
            raw_interrupts = getattr(state, "interrupts", None)

        hitl_payload = _extract_hitl_payload(raw_interrupts)
        if not hitl_payload:
            return _extract_text(response["messages"][-1].content)

        decisions = await _resolve_decisions(hitl_payload, approval_handler)
        current_input = Command(resume={"decisions": decisions})


async def _stream_agent_async(
    active_agent: Any,
    cleaned: str,
    thread_id: str,
    *,
    approval_handler: ApprovalHandler | None = None,
    on_tool_call: ToolCallHandler | None = None,
) -> AsyncIterator[str]:
    if not hasattr(active_agent, "astream"):
        yield await _invoke_agent_async(
            active_agent,
            cleaned,
            thread_id,
            approval_handler=approval_handler,
        )
        return

    current_input: Any = {"messages": [{"role": "user", "content": cleaned}]}
    supports_updates = hasattr(active_agent, "aget_state")
    run_config = {"configurable": {"thread_id": thread_id}}

    while True:
        kwargs: dict[str, Any] = {
            "stream_mode": ["messages", "updates"] if supports_updates else "messages"
        }
        if _accepts_config(active_agent.astream):
            kwargs["config"] = run_config

        pending_interrupts: Any = None
        async for item in active_agent.astream(current_input, **kwargs):
            interrupts, text = _split_stream_item(item, supports_updates, on_tool_call=on_tool_call)
            if interrupts is not None:
                pending_interrupts = interrupts
            elif text is not None:
                yield text

        if not pending_interrupts and supports_updates and _has_checkpointer(active_agent):
            state = await active_agent.aget_state(run_config)
            pending_interrupts = getattr(state, "interrupts", None)

        hitl_payload = _extract_hitl_payload(pending_interrupts)
        if not hitl_payload:
            break

        decisions = await _resolve_decisions(hitl_payload, approval_handler)
        current_input = Command(resume={"decisions": decisions})


async def ahandle_query(
    question: str,
    thread_id: str = "default",
    *,
    agent: Any = None,
    approval_handler: ApprovalHandler | None = None,
) -> str:
    """Async entry point for user queries - applies guardrails, handles HITL approvals, and returns answer."""
    cleaned, blocked_msg = _prepare_query(question)
    if blocked_msg is not None or cleaned is None:
        return blocked_msg or "Please enter a valid question."

    logger.info("Handling query (async): %s (thread=%s)", cleaned, thread_id)
    if agent is not None:
        return _sanitize_output(
            await _invoke_agent_async(
                agent,
                cleaned,
                thread_id,
                approval_handler=approval_handler,
            )
        )

    async with open_async_checkpointer() as checkpointer, open_mcp_tools() as mcp_tools:
        active_agent = await build_agent(checkpointer=checkpointer, mcp_tools=mcp_tools)
        return _sanitize_output(
            await _invoke_agent_async(
                active_agent,
                cleaned,
                thread_id,
                approval_handler=approval_handler,
            )
        )


async def astream_query(
    question: str,
    thread_id: str = "default",
    *,
    agent: Any = None,
    approval_handler: ApprovalHandler | None = None,
    on_tool_call: ToolCallHandler | None = None,
) -> AsyncIterator[str]:
    """Stream text tokens asynchronously, applying input/output guardrails and HITL approvals."""
    cleaned, blocked_msg = _prepare_query(question)
    if blocked_msg is not None or cleaned is None:
        yield blocked_msg or "Please enter a valid question."
        return

    logger.info("Streaming query (async): %s (thread=%s)", cleaned, thread_id)
    if agent is not None:
        async for token in _stream_agent_async(
            agent,
            cleaned,
            thread_id,
            approval_handler=approval_handler,
            on_tool_call=on_tool_call,
        ):
            yield _sanitize_output(token)
        return

    async with open_async_checkpointer() as checkpointer, open_mcp_tools() as mcp_tools:
        active_agent = await build_agent(checkpointer=checkpointer, mcp_tools=mcp_tools)
        async for token in _stream_agent_async(
            active_agent,
            cleaned,
            thread_id,
            approval_handler=approval_handler,
            on_tool_call=on_tool_call,
        ):
            yield _sanitize_output(token)


def handle_query(
    question: str,
    thread_id: str = "default",
    *,
    agent: Any = None,
    approval_handler: ApprovalHandler | None = None,
) -> str:
    """Synchronous entry point for user queries, SqliteSaver agents, and sync test doubles."""
    cleaned, blocked_msg = _prepare_query(question)
    if blocked_msg is not None or cleaned is None:
        return blocked_msg or "Please enter a valid question."

    logger.info("Handling query: %s (thread=%s)", cleaned, thread_id)
    if agent is None:
        return asyncio.run(
            ahandle_query(cleaned, thread_id=thread_id, approval_handler=approval_handler)
        )

    if hasattr(agent, "invoke"):
        return _sanitize_output(_invoke_agent_sync(agent, cleaned, thread_id, approval_handler=approval_handler))

    return _sanitize_output(
        asyncio.run(
            _invoke_agent_async(
                agent,
                cleaned,
                thread_id,
                approval_handler=approval_handler,
            )
        )
    )


def stream_query(
    question: str,
    thread_id: str = "default",
    *,
    agent: Any = None,
    approval_handler: ApprovalHandler | None = None,
) -> Iterator[str]:
    """Synchronous streaming helper for callers providing a sync agent double."""
    cleaned, blocked_msg = _prepare_query(question)
    if blocked_msg is not None or cleaned is None:
        yield blocked_msg or "Please enter a valid question."
        return

    logger.info("Streaming query: %s (thread=%s)", cleaned, thread_id)
    if agent is None:

        async def _collect() -> list[str]:
            return [
                token
                async for token in astream_query(
                    cleaned,
                    thread_id=thread_id,
                    approval_handler=approval_handler,
                )
            ]

        yield from asyncio.run(_collect())
        return

    if not hasattr(agent, "stream"):
        yield handle_query(cleaned, thread_id=thread_id, agent=agent, approval_handler=approval_handler)
        return

    current_input: Any = {"messages": [{"role": "user", "content": cleaned}]}
    supports_updates = hasattr(agent, "get_state")
    run_config = {"configurable": {"thread_id": thread_id}}

    while True:
        kwargs: dict[str, Any] = {
            "stream_mode": ["messages", "updates"] if supports_updates else "messages"
        }
        if _accepts_config(agent.stream):
            kwargs["config"] = run_config

        pending_interrupts: Any = None
        for item in agent.stream(current_input, **kwargs):
            interrupts, text = _split_stream_item(item, supports_updates)
            if interrupts is not None:
                pending_interrupts = interrupts
            elif text is not None:
                yield _sanitize_output(text)

        if not pending_interrupts and supports_updates and _has_checkpointer(agent):
            pending_interrupts = getattr(agent.get_state(run_config), "interrupts", None)

        hitl_payload = _extract_hitl_payload(pending_interrupts)
        if not hitl_payload:
            break

        decisions = _resolve_decisions_sync(hitl_payload, approval_handler)
        current_input = Command(resume={"decisions": decisions})
