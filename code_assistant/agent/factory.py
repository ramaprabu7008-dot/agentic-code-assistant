from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langgraph.checkpoint.base import BaseCheckpointSaver

from code_assistant.agent.tools import (
    glob_files,
    grep_search,
    list_files,
    query_code_graph,
    search_codebase,
    search_exact,
)
from code_assistant.agent.tools.filesystem_tools import (
    append_file,
    delete_file,
    edit_file,
    file_exists,
    list_directory,
    read_file,
    write_file,
)
from code_assistant.agent.tools.terminal_tools import run_command, run_in_directory
from code_assistant.config import config
from code_assistant.context.project_instructions import load_project_instructions
from code_assistant.guardrails import ContentGuardrailsMiddleware, ModelSafetyJudge
from code_assistant.llm.factory import get_llm
from code_assistant.mcp.client import get_mcp_tools
from code_assistant.memory.short_term import get_checkpointer, get_summarization_middleware
from code_assistant.observability.logger import get_logger
from code_assistant.skills.skill_tools import build_skills_prompt, load_skill

logger = get_logger(__name__)

_BROWSER_GUARDED_TOOLS = ("browser_navigate", "browser_snapshot", "browser_click")
_DEFAULT_MODEL_CALL_LIMIT = 15
_DEFAULT_BROWSER_TOOL_LIMIT = 5

SYSTEM_PROMPT = """You are a senior software engineer working interactively in the current working directory ('.').
Workflow & tool rules:
- Inspect before editing: never guess file contents or ask which project to inspect — call a tool first.
- Local codebase search & inspection: use grep_search (fast exact/regex), glob_files (filename patterns),
  search_codebase (semantic search), list_files(directory="."), query_code_graph, search_exact, or read_file.
- Editing files: prefer surgical edit_file (old_text -> new_text) over rewriting entire files with write_file;
  always read_file around target lines before calling edit_file.
- Verification: after modifying code, run relevant tests or linters via run_command when available.
- Remote GitHub repository (any "owner/repo" or "GitHub repo"): NEVER call list_files; ALWAYS call
  get_file_contents(owner="...", repo="...", path=""), search_code, search_repositories, list_commits,
  list_issues, or list_pull_requests.
- Web automation: call browser_navigate, browser_snapshot, browser_click, browser_type,
  browser_press_key, browser_navigate_back, or browser_close.
- Other filesystem & shell: call write_file, append_file, delete_file, list_directory, file_exists,
  or run_in_directory.
Reference specific file names, symbol names, and line numbers from observed tool output.
If you cannot find something in the codebase, say so explicitly."""


def _dedupe_tools(tools: Sequence[Any]) -> list[Any]:
    """Keep unique tool names (preserving priority order) to prevent provider schema errors."""
    unique: list[Any] = []
    seen_names: set[str] = set()
    for tool in tools:
        name = getattr(tool, "name", None)
        if name is not None:
            if name in seen_names:
                logger.debug("Skipping duplicate tool name: %s", name)
                continue
            seen_names.add(name)
        unique.append(tool)
    return unique


def _build_hitl_middleware(tool_names: set[str | None]) -> HumanInTheLoopMiddleware | None:
    """Build HumanInTheLoopMiddleware for configured high-impact tools present on the agent."""
    hitl_cfg = config.get("hitl", {})
    raw_tools = hitl_cfg.get("interrupt_on", []) if isinstance(hitl_cfg, dict) else []
    interrupt_map: dict[str, bool] = {
        str(name): True for name in raw_tools if name in tool_names
    }
    if not interrupt_map:
        return None
    return HumanInTheLoopMiddleware(interrupt_on=interrupt_map)


def _build_content_guardrails(*, use_model_judge: bool = False) -> ContentGuardrailsMiddleware:
    """Build hybrid ContentGuardrailsMiddleware (Layer-1 deterministic + optional Layer-2 model judge)."""
    cfg = config.get("guardrails", {})
    if not isinstance(cfg, dict):
        cfg = {}
    model_judge: ModelSafetyJudge | None = None
    mb_cfg = cfg.get("model_based", {})
    if use_model_judge and isinstance(mb_cfg, dict) and mb_cfg.get("enabled", True):
        model_judge = ModelSafetyJudge(
            provider=str(mb_cfg.get("provider", "ollama")),
            model=str(mb_cfg.get("model", "qwen2.5:3b")),
            base_url=mb_cfg.get("base_url"),
            fail_open=bool(mb_cfg.get("fail_open", True)),
            timeout_seconds=float(mb_cfg.get("timeout_seconds", 15.0)),
        )
    return ContentGuardrailsMiddleware(
        block_prompt_injection=bool(cfg.get("block_prompt_injection", True)),
        redact_secrets=bool(cfg.get("redact_secrets", True)),
        protect_sensitive_paths=bool(cfg.get("protect_sensitive_paths", True)),
        restrict_workspace=bool(cfg.get("restrict_workspace", True)),
        max_input_chars=int(cfg.get("max_input_chars", 16000)),
        model_judge=model_judge,
    )


def _build_default_middleware(
    active_llm: Any,
    tools: Sequence[Any],
    *,
    summarize: bool,
    hitl: bool = False,
    guardrails: bool = True,
    model_guardrails: bool = False,
) -> list[Any]:
    """Attach guardrails, STM summarization, optional HITL gates, and call-limit middleware."""
    items: list[Any] = []
    if guardrails:
        items.append(_build_content_guardrails(use_model_judge=model_guardrails))
    if summarize:
        items.append(get_summarization_middleware(llm=active_llm))

    tool_names = {getattr(tool, "name", None) for tool in tools}
    if hitl:
        hitl_middleware = _build_hitl_middleware(tool_names)
        if hitl_middleware is not None:
            items.append(hitl_middleware)

    raw_cfg = config.get("guardrails", {})
    cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    model_limit = int(cfg.get("model_call_limit", _DEFAULT_MODEL_CALL_LIMIT))
    browser_limit = int(cfg.get("browser_tool_limit", _DEFAULT_BROWSER_TOOL_LIMIT))
    items.append(ModelCallLimitMiddleware(run_limit=model_limit, exit_behavior="end"))
    for guarded_tool in _BROWSER_GUARDED_TOOLS:
        if guarded_tool in tool_names:
            items.append(
                ToolCallLimitMiddleware(
                    tool_name=guarded_tool,
                    run_limit=browser_limit,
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
    use_hitl: bool | None = None,
    use_guardrails: bool | None = None,
    use_model_guardrails: bool | None = None,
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

    tools = _dedupe_tools([
        search_codebase,
        grep_search,
        glob_files,
        run_command,
        run_in_directory,
        read_file,
        edit_file,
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
    ])

    prompt_parts = [SYSTEM_PROMPT]
    project_instructions = load_project_instructions()
    if project_instructions:
        prompt_parts.append(project_instructions)
    skills_prompt = build_skills_prompt()
    if skills_prompt:
        prompt_parts.append(skills_prompt)
    system_prompt = "\n\n".join(prompt_parts)

    hitl_cfg = config.get("hitl", {})
    hitl_cfg_enabled = bool(hitl_cfg.get("enabled", True)) if isinstance(hitl_cfg, dict) else True
    hitl_active = use_hitl if use_hitl is not None else (hitl_cfg_enabled and active_checkpointer is not None)
    guardrails_cfg = config.get("guardrails", {})
    guardrails_cfg_enabled = bool(guardrails_cfg.get("enabled", True)) if isinstance(guardrails_cfg, dict) else True
    guardrails_active = use_guardrails if use_guardrails is not None else guardrails_cfg_enabled
    mb_cfg = guardrails_cfg.get("model_based", {}) if isinstance(guardrails_cfg, dict) else {}
    mb_enabled = bool(mb_cfg.get("enabled", True)) if isinstance(mb_cfg, dict) else True
    model_guardrails_active = (
        use_model_guardrails if use_model_guardrails is not None else (guardrails_active and mb_enabled and llm is None)
    )

    if middleware is not None:
        active_middleware = list(middleware) if isinstance(middleware, (list, tuple)) else [middleware]
    else:
        active_middleware = _build_default_middleware(
            active_llm,
            tools,
            summarize=summarize,
            hitl=hitl_active,
            guardrails=guardrails_active,
            model_guardrails=model_guardrails_active,
        )

    logger.info(
        "Creating agent (memory=%s, hitl=%s, guardrails=%s, model_judge=%s, middleware=%d, mcp_tools=%d)",
        active_checkpointer is not None,
        hitl_active,
        guardrails_active,
        model_guardrails_active,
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
