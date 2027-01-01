from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk

from code_assistant.agent.factory import build_agent
from code_assistant.mcp.client import open_mcp_tools
from code_assistant.memory.short_term import open_async_checkpointer
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)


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


async def _invoke_agent_async(active_agent: Any, cleaned: str, thread_id: str) -> str:
    payload = {"messages": [{"role": "user", "content": cleaned}]}
    if hasattr(active_agent, "ainvoke"):
        if _accepts_config(active_agent.ainvoke):
            response = await active_agent.ainvoke(payload, config={"configurable": {"thread_id": thread_id}})
        else:
            response = await active_agent.ainvoke(payload)
        return _extract_text(response["messages"][-1].content)

    if _accepts_config(active_agent.invoke):
        response = active_agent.invoke(payload, config={"configurable": {"thread_id": thread_id}})
    else:
        response = active_agent.invoke(payload)
    return _extract_text(response["messages"][-1].content)


async def _stream_agent_async(active_agent: Any, cleaned: str, thread_id: str) -> AsyncIterator[str]:
    if not hasattr(active_agent, "astream"):
        yield await _invoke_agent_async(active_agent, cleaned, thread_id)
        return

    payload = {"messages": [{"role": "user", "content": cleaned}]}
    kwargs: dict[str, Any] = {"stream_mode": "messages"}
    if _accepts_config(active_agent.astream):
        kwargs["config"] = {"configurable": {"thread_id": thread_id}}

    async for item in active_agent.astream(payload, **kwargs):
        message = item[0] if isinstance(item, tuple) and item else item
        if not isinstance(message, (AIMessage, AIMessageChunk)):
            continue
        text = _extract_text(message.content)
        if text:
            yield text


async def ahandle_query(question: str, thread_id: str = "default", *, agent: Any = None) -> str:
    """Async entry point for user queries - runs the compiled agent and returns its answer."""
    cleaned = question.strip()
    if not cleaned:
        return "Please enter a valid question."

    logger.info("Handling query (async): %s (thread=%s)", cleaned, thread_id)
    if agent is not None:
        return await _invoke_agent_async(agent, cleaned, thread_id)

    async with open_async_checkpointer() as checkpointer, open_mcp_tools() as mcp_tools:
        active_agent = await build_agent(checkpointer=checkpointer, mcp_tools=mcp_tools)
        return await _invoke_agent_async(active_agent, cleaned, thread_id)


async def astream_query(question: str, thread_id: str = "default", *, agent: Any = None) -> AsyncIterator[str]:
    """Stream text tokens asynchronously from the compiled agent."""
    cleaned = question.strip()
    if not cleaned:
        yield "Please enter a valid question."
        return

    logger.info("Streaming query (async): %s (thread=%s)", cleaned, thread_id)
    if agent is not None:
        async for token in _stream_agent_async(agent, cleaned, thread_id):
            yield token
        return

    async with open_async_checkpointer() as checkpointer, open_mcp_tools() as mcp_tools:
        active_agent = await build_agent(checkpointer=checkpointer, mcp_tools=mcp_tools)
        async for token in _stream_agent_async(active_agent, cleaned, thread_id):
            yield token


def handle_query(question: str, thread_id: str = "default", *, agent: Any = None) -> str:
    """Synchronous entry point for user queries and sync test doubles."""
    cleaned = question.strip()
    if not cleaned:
        return "Please enter a valid question."

    logger.info("Handling query: %s (thread=%s)", cleaned, thread_id)
    if agent is None:
        return asyncio.run(ahandle_query(cleaned, thread_id=thread_id))

    if hasattr(agent, "invoke"):
        payload = {"messages": [{"role": "user", "content": cleaned}]}
        if _accepts_config(agent.invoke):
            response = agent.invoke(payload, config={"configurable": {"thread_id": thread_id}})
        else:
            response = agent.invoke(payload)
        return _extract_text(response["messages"][-1].content)

    return asyncio.run(_invoke_agent_async(agent, cleaned, thread_id))


def stream_query(question: str, thread_id: str = "default", *, agent: Any = None) -> Iterator[str]:
    """Synchronous streaming helper for callers providing a sync agent double."""
    cleaned = question.strip()
    if not cleaned:
        yield "Please enter a valid question."
        return

    logger.info("Streaming query: %s (thread=%s)", cleaned, thread_id)
    if agent is None:

        async def _collect() -> list[str]:
            return [token async for token in astream_query(cleaned, thread_id=thread_id)]

        yield from asyncio.run(_collect())
        return

    if not hasattr(agent, "stream"):
        yield handle_query(cleaned, thread_id=thread_id, agent=agent)
        return

    payload = {"messages": [{"role": "user", "content": cleaned}]}
    kwargs: dict[str, Any] = {"stream_mode": "messages"}
    if _accepts_config(agent.stream):
        kwargs["config"] = {"configurable": {"thread_id": thread_id}}

    for item in agent.stream(payload, **kwargs):
        message = item[0] if isinstance(item, tuple) and item else item
        if not isinstance(message, (AIMessage, AIMessageChunk)):
            continue
        text = _extract_text(message.content)
        if text:
            yield text
