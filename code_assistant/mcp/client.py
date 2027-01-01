from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from code_assistant.mcp.config import load_mcp_configs
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)


def _prepare_client_configs(configs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """Strip non-transport keys like enabled_tools and return per-server tool allowlists."""
    allowed_by_server: dict[str, set[str]] = {}
    client_configs: dict[str, Any] = {}
    for server_name, server_cfg in configs.items():
        cleaned_cfg = dict(server_cfg) if isinstance(server_cfg, dict) else {}
        raw_enabled = cleaned_cfg.pop("enabled_tools", None)
        if isinstance(raw_enabled, list) and raw_enabled:
            allowed_by_server[server_name] = {str(name) for name in raw_enabled}
        client_configs[server_name] = cleaned_cfg
    return client_configs, allowed_by_server


def _filter_server_tools(tools: list[Any], allowed: set[str] | None) -> list[Any]:
    """Filter MCP tool objects to allowed names when an allowlist is configured."""
    if allowed is None:
        return list(tools)
    return [t for t in tools if getattr(t, "name", None) in allowed]


async def get_mcp_tools() -> list[Any]:
    """Connect to configured MCP servers statelessly and return their tools."""
    configs = load_mcp_configs()
    if not configs:
        logger.info("No MCP servers configured")
        return []

    client_configs, allowed_by_server = _prepare_client_configs(configs)
    logger.info("Connecting to MCP servers: %s", list(client_configs.keys()))
    client = MultiServerMCPClient(client_configs)

    if not allowed_by_server:
        tools = await client.get_tools()
    else:
        tools = []
        for server_name in client_configs:
            server_tools = await client.get_tools(server_name=server_name)
            tools.extend(_filter_server_tools(server_tools, allowed_by_server.get(server_name)))

    logger.info("Loaded %d tools from MCP servers", len(tools))
    return tools


@asynccontextmanager
async def open_mcp_tools() -> AsyncIterator[list[Any]]:
    """Open persistent MCP sessions so stateful servers (e.g. Playwright) keep browser state."""
    configs = load_mcp_configs()
    if not configs:
        logger.info("No MCP servers configured")
        yield []
        return

    client_configs, allowed_by_server = _prepare_client_configs(configs)
    logger.info("Opening persistent MCP sessions: %s", list(client_configs.keys()))
    client = MultiServerMCPClient(client_configs)

    tools: list[Any] = []
    async with AsyncExitStack() as stack:
        for server_name in client_configs:
            try:
                session = await stack.enter_async_context(client.session(server_name))
                server_tools = await load_mcp_tools(session, server_name=server_name)
                tools.extend(_filter_server_tools(server_tools, allowed_by_server.get(server_name)))
            except Exception as exc:
                logger.warning("Skipping MCP server '%s' (unavailable): %s", server_name, exc)

        logger.info("Loaded %d tools across active MCP sessions", len(tools))
        yield tools
