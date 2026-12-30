from __future__ import annotations

from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from code_assistant.mcp.config import load_mcp_configs
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)


async def get_mcp_tools() -> list[Any]:
    """Connect to all configured MCP servers and return their tools."""
    configs = load_mcp_configs()
    if not configs:
        logger.info("No MCP servers configured")
        return []

    logger.info("Connecting to MCP servers: %s", list(configs.keys()))
    client = MultiServerMCPClient(configs)
    tools = await client.get_tools()
    logger.info("Loaded %d tools from MCP servers", len(tools))
    return tools
