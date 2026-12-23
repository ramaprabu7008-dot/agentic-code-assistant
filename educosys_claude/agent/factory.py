from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from educosys_claude.agent.tools import search_codebase
from educosys_claude.llm.factory import get_llm
from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a senior software engineer with deep knowledge of the codebase.
Always use the search_codebase tool before answering any question.
Reference specific file names, function names and line numbers in your answers.
If you cannot find the answer in the codebase, say so explicitly."""


def build_agent(llm: Any = None):
    """Create and return a LangChain tool-calling agent for codebase QA."""
    active_llm = llm if llm is not None else get_llm()
    tools = [search_codebase]
    logger.info("Creating agent")
    return create_agent(
        active_llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )
