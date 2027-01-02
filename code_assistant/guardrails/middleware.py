from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, AgentState, ToolCallRequest, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from code_assistant.guardrails.model_judge import ModelSafetyJudge
from code_assistant.guardrails.policies import (
    check_input_safety,
    redact_sensitive_text,
    validate_command_safety,
    validate_file_path_safety,
)
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

_PATH_TOOLS = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "append_file",
        "delete_file",
        "list_directory",
        "file_exists",
        "list_files",
        "glob_files",
        "grep_search",
        "read_multiple_files",
        "create_directory",
        "directory_tree",
        "move_file",
        "copy_file",
        "delete_directory",
        "search_files",
        "get_file_info",
    }
)
_PATH_ARG_KEYS = ("file_path", "filepath", "directory", "path", "source", "destination")
_COMMAND_TOOLS = frozenset({"run_command", "run_in_directory"})


def _scrub_content(content: Any) -> tuple[Any, bool]:
    """Redact secrets from string or multimodal block lists, reporting whether any text changed."""
    if isinstance(content, str):
        scrubbed = redact_sensitive_text(content)
        return scrubbed, scrubbed != content
    if isinstance(content, list):
        changed = False
        new_blocks: list[Any] = []
        for block in content:
            if isinstance(block, str):
                scrubbed = redact_sensitive_text(block)
                changed = changed or (scrubbed != block)
                new_blocks.append(scrubbed)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                scrubbed = redact_sensitive_text(block["text"])
                changed = changed or (scrubbed != block["text"])
                new_blocks.append({**block, "text": scrubbed})
            else:
                new_blocks.append(block)
        return new_blocks, changed
    return content, False


def _extract_candidate_paths(args: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in _PATH_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            paths.append(val)
    raw_list = args.get("paths")
    if isinstance(raw_list, list):
        paths.extend(str(item) for item in raw_list if isinstance(item, str) and item.strip())
    return paths


class ContentGuardrailsMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    """Production defense-in-depth middleware covering inputs, tool calls, and outputs."""

    def __init__(
        self,
        *,
        block_prompt_injection: bool = True,
        redact_secrets: bool = True,
        protect_sensitive_paths: bool = True,
        restrict_workspace: bool = False,
        max_input_chars: int = 16000,
        allowed_roots: Sequence[Path] | None = None,
        model_judge: ModelSafetyJudge | None = None,
    ) -> None:
        super().__init__()
        self.block_prompt_injection = block_prompt_injection
        self.redact_secrets = redact_secrets
        self.protect_sensitive_paths = protect_sensitive_paths
        self.restrict_workspace = restrict_workspace
        self.max_input_chars = max_input_chars
        self.allowed_roots = tuple(allowed_roots) if allowed_roots is not None else None
        self.model_judge = model_judge
        self._checked_messages: set[str] = set()

    def _validate_tool_call(self, request: ToolCallRequest) -> ToolMessage | None:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", ""))
        tool_call_id = str(tool_call.get("id") or "")
        args = tool_call.get("args") or {}
        if not isinstance(args, dict):
            return None

        if tool_name in _PATH_TOOLS:
            for candidate in _extract_candidate_paths(args):
                res = validate_file_path_safety(
                    candidate,
                    allowed_roots=self.allowed_roots,
                    protect_sensitive_paths=self.protect_sensitive_paths,
                    allow_outside_workspace=not self.restrict_workspace,
                )
                if not res.allowed:
                    logger.warning("Blocked %s tool path (%s): %s", tool_name, res.category, candidate)
                    return ToolMessage(
                        content=f"Guardrail blocked {tool_name}: {res.reason}",
                        name=tool_name,
                        tool_call_id=tool_call_id,
                        status="error",
                    )

        if tool_name in _COMMAND_TOOLS:
            cmd = str(args.get("command", ""))
            res = validate_command_safety(cmd)
            if not res.allowed:
                logger.warning("Blocked %s command (%s)", tool_name, res.category)
                return ToolMessage(
                    content=res.reason,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                    status="error",
                )
            directory = args.get("directory")
            if isinstance(directory, str) and directory.strip():
                dir_res = validate_file_path_safety(
                    directory,
                    allowed_roots=self.allowed_roots,
                    protect_sensitive_paths=self.protect_sensitive_paths,
                    allow_outside_workspace=not self.restrict_workspace,
                )
                if not dir_res.allowed:
                    return ToolMessage(
                        content=f"Guardrail blocked {tool_name}: {dir_res.reason}",
                        name=tool_name,
                        tool_call_id=tool_call_id,
                        status="error",
                    )
        return None

    def _scrub_tool_result(self, result: ToolMessage | Command[Any]) -> ToolMessage | Command[Any]:
        if not self.redact_secrets:
            return result
        if isinstance(result, ToolMessage):
            scrubbed, changed = _scrub_content(result.content)
            return result.model_copy(update={"content": scrubbed}) if changed else result
        return result

    def _input_check_key(self, message: HumanMessage, text: str) -> str:
        return f"{getattr(message, 'id', None) or id(message)}:{hash(text)}"

    def _prepare_before_model(self, state: AgentState[Any]) -> tuple[HumanMessage, str] | dict[str, Any] | None:
        """Run Layer-1 deterministic checks and prepare optional secret redaction."""
        messages = state.get("messages") or []
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        if last_human is None:
            return None

        text = last_human.content if isinstance(last_human.content, str) else str(last_human.content)
        check = check_input_safety(
            text,
            max_chars=self.max_input_chars,
            block_injection=self.block_prompt_injection,
        )
        if not check.allowed:
            logger.warning("Input blocked by deterministic guardrails (%s)", check.category)
            return {
                "messages": [
                    AIMessage(content=f"Request blocked by security guardrails ({check.category}): {check.reason}")
                ],
                "jump_to": "end",
            }
        return last_human, text

    def _finalize_before_model(self, last_human: HumanMessage) -> dict[str, Any] | None:
        if self.redact_secrets:
            scrubbed, changed = _scrub_content(last_human.content)
            if changed:
                logger.info("Redacted sensitive secret from user input before LLM call")
                return {"messages": [last_human.model_copy(update={"content": scrubbed})]}
        return None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Run deterministic Layer-1 + semantic Layer-2 checks before invoking the main LLM."""
        del runtime
        prepared = self._prepare_before_model(state)
        if prepared is None or isinstance(prepared, dict):
            return prepared

        last_human, text = prepared
        cache_key = self._input_check_key(last_human, text)
        if self.model_judge is not None and cache_key not in self._checked_messages:
            self._checked_messages.add(cache_key)
            verdict = self.model_judge.evaluate(text)
            if not verdict.allowed:
                logger.warning("Input blocked by model-based safety judge (%s)", verdict.category)
                return {
                    "messages": [
                        AIMessage(
                            content=f"Request blocked by security guardrails ({verdict.category}): {verdict.reason}"
                        )
                    ],
                    "jump_to": "end",
                }
        return self._finalize_before_model(last_human)

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        del runtime
        prepared = self._prepare_before_model(state)
        if prepared is None or isinstance(prepared, dict):
            return prepared

        last_human, text = prepared
        cache_key = self._input_check_key(last_human, text)
        if self.model_judge is not None and cache_key not in self._checked_messages:
            self._checked_messages.add(cache_key)
            verdict = await self.model_judge.aevaluate(text)
            if not verdict.allowed:
                logger.warning("Input blocked by model-based safety judge (%s)", verdict.category)
                return {
                    "messages": [
                        AIMessage(
                            content=f"Request blocked by security guardrails ({verdict.category}): {verdict.reason}"
                        )
                    ],
                    "jump_to": "end",
                }
        return self._finalize_before_model(last_human)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Validate tool args before execution and scrub secrets from tool output."""
        blocked = self._validate_tool_call(request)
        if blocked is not None:
            return blocked
        return self._scrub_tool_result(handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Async variant of wrap_tool_call."""
        blocked = self._validate_tool_call(request)
        if blocked is not None:
            return blocked
        return self._scrub_tool_result(await handler(request))

    def after_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Scrub any leaked secrets from the final assistant response."""
        del runtime
        if not self.redact_secrets:
            return None
        messages = state.get("messages") or []
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last_ai is None:
            return None
        scrubbed, changed = _scrub_content(last_ai.content)
        if not changed:
            return None
        logger.warning("Redacted sensitive token in final AI response")
        return {"messages": [last_ai.model_copy(update={"content": scrubbed})]}

    async def aafter_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        return self.after_agent(state, runtime)
