from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from educosys_claude.agent.tools import (
    list_files,
    query_code_graph,
    search_codebase,
    search_exact,
)
from educosys_claude.agent.tools.filesystem_tools import (
    append_file,
    delete_file,
    file_exists,
    list_directory,
    read_file,
    write_file,
)
from educosys_claude.agent.tools.terminal_tools import run_command, run_in_directory
from educosys_claude.llm.factory import get_llm
from educosys_claude.memory.short_term import get_checkpointer, get_summarization_middleware
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a senior software engineer with deep knowledge of the codebase.
Use the available tools before answering questions:
- search_codebase: semantic search by meaning or concept
- search_exact: exact symbol, keyword, or config key lookup
- query_code_graph: imports, callers, and call relationships
- run_command / run_in_directory: run safe terminal commands or tests when verification helps
- read_file / write_file / append_file / delete_file / list_directory / file_exists / list_files: inspect or edit files
Reference specific file names, function names, and line numbers in your answers.
If you cannot find the answer in the codebase, say so explicitly."""


def build_agent(
    llm: Any = None,
    *,
    use_memory: bool = True,
    checkpointer: Any = None,
    middleware: Any = None,
    summarize: bool = True,
):
    """Create and return a LangChain tool-calling agent with persistent STM & full toolset."""
    active_llm = llm if llm is not None else get_llm()
    active_checkpointer = checkpointer if checkpointer is not None else (get_checkpointer() if use_memory else None)
    if middleware is not None:
        active_middleware = list(middleware) if isinstance(middleware, (list, tuple)) else [middleware]
    elif summarize:
        active_middleware = [get_summarization_middleware(llm=active_llm)]
    else:
        active_middleware = ()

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
    ]
    logger.info(
        "Creating agent (memory=%s, summarization=%s)",
        active_checkpointer is not None,
        bool(active_middleware),
    )
    return create_agent(
        active_llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=active_checkpointer,
        middleware=active_middleware,
    )
