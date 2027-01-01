from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langgraph.checkpoint.base import BaseCheckpointSaver

from code_assistant.agent.tools import (
    list_files,
    query_code_graph,
    search_codebase,
    search_exact,
)
from code_assistant.agent.tools.filesystem_tools import (
    append_file,
    delete_file,
    file_exists,
    list_directory,
    read_file,
    write_file,
)
from code_assistant.agent.tools.terminal_tools import run_command, run_in_directory
from code_assistant.llm.factory import get_llm
from code_assistant.mcp.client import get_mcp_tools
from code_assistant.memory.short_term import get_checkpointer, get_summarization_middleware
from code_assistant.observability.logger import get_logger
from code_assistant.skills.skill_tools import build_skills_prompt, load_skill

logger = get_logger(__name__)

_BROWSER_GUARDED_TOOLS = ("browser_navigate", "browser_snapshot", "browser_click")
_DEFAULT_MODEL_CALL_LIMIT = 15
_DEFAULT_BROWSER_TOOL_LIMIT = 5

SYSTEM_PROMPT = """You are a senior software engineer inspecting a codebase in the current working directory ('.').
Tool selection rules:
- Never ask which project or folder to inspect, and never write "I will check..." without calling a tool first.
- Local codebase ("this project", "this codebase", local files): call search_codebase, list_files(directory="."),
  read_file, search_exact, or query_code_graph.
- Remote GitHub repository (any "owner/repo" or "GitHub repo"): NEVER call list_files; ALWAYS call
  get_file_contents(owner="...", repo="...", path=""), search_code, search_repositories, list_commits,
  list_issues, or list_pull_requests.
- Web automation: call browser_navigate, browser_snapshot, browser_click, browser_type,
  browser_press_key, browser_navigate_back, or browser_close.
- Filesystem & shell: call write_file, append_file, delete_file, list_directory, file_exists,
  run_command, or run_in_directory.
Reference specific file names, function names, and line numbers in your answers.
If you cannot find the answer in the codebase, say so explicitly."""


def _build_default_middleware(active_llm: Any, tools: Sequence[Any], *, summarize: bool) -> list[Any]:
    """Attach STM summarization plus model/tool call-limit safety guardrails."""
    items: list[Any] = []
    if summarize:
        items.append(get_summarization_middleware(llm=active_llm))

    items.append(ModelCallLimitMiddleware(run_limit=_DEFAULT_MODEL_CALL_LIMIT, exit_behavior="end"))
    tool_names = {getattr(tool, "name", None) for tool in tools}
    for guarded_tool in _BROWSER_GUARDED_TOOLS:
        if guarded_tool in tool_names:
            items.append(
                ToolCallLimitMiddleware(
                    tool_name=guarded_tool,
                    run_limit=_DEFAULT_BROWSER_TOOL_LIMIT,
                    exit_behavior="end",
                )
            )
    return items


async def build_agent(
    llm: Any = None,
    *,
    use_memory: bool = True,
    checkpointer: Any = None,
    middleware: Any = None,
    summarize: bool = True,
    include_mcp: bool = True,
    mcp_tools: Sequence[Any] | None = None,
):
    """Create and return a LangChain tool-calling agent with persistent STM & MCP tools."""
    if checkpointer is None and isinstance(llm, BaseCheckpointSaver):
        checkpointer, llm = llm, None

    active_llm = llm if llm is not None else get_llm()
    active_checkpointer = checkpointer if checkpointer is not None else (get_checkpointer() if use_memory else None)

    if mcp_tools is not None:
        loaded_mcp_tools = list(mcp_tools)
    elif include_mcp:
        try:
            loaded_mcp_tools = await get_mcp_tools()
        except Exception as exc:
            logger.warning("Skipping MCP tools (server unavailable): %s", exc)
            loaded_mcp_tools = []
    else:
        loaded_mcp_tools = []

    tools = [
        search_codebase,
        run_command,
        run_in_directory,
        read_file,
        write_file,
        append_file,
        delete_file,
        list_directory,
        file_exists,
        search_exact,
        query_code_graph,
        list_files,
        load_skill,
        *loaded_mcp_tools,
    ]

    skills_prompt = build_skills_prompt()
    system_prompt = f"{SYSTEM_PROMPT}\n\n{skills_prompt}" if skills_prompt else SYSTEM_PROMPT

    if middleware is not None:
        active_middleware = list(middleware) if isinstance(middleware, (list, tuple)) else [middleware]
    else:
        active_middleware = _build_default_middleware(active_llm, tools, summarize=summarize)

    logger.info(
        "Creating agent (memory=%s, middleware=%d, mcp_tools=%d)",
        active_checkpointer is not None,
        len(active_middleware),
        len(loaded_mcp_tools),
    )
    return create_agent(
        active_llm,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=active_checkpointer,
        middleware=active_middleware,
    )
