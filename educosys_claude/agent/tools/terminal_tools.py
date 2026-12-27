from __future__ import annotations

import os
import subprocess

from langchain.tools import tool

from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

_BLOCKED_COMMANDS = ("rm -rf /", "mkfs", "dd if=", ":(){:|:&};:")
_TIMEOUT_SECONDS = 30


def _is_blocked(command: str) -> bool:
    """Reject destructive shell patterns before invoking subprocess."""
    lowered = command.lower()
    return any(blocked in lowered for blocked in _BLOCKED_COMMANDS)


def _format_result(result: subprocess.CompletedProcess[str]) -> str:
    """Format stdout, stderr, and non-zero exit code cleanly for the agent."""
    parts: list[str] = []
    if result.stdout:
        parts.append(result.stdout.rstrip())
    if result.stderr:
        parts.append(f"STDERR: {result.stderr.rstrip()}")
    if result.returncode != 0:
        parts.append(f"Exit code: {result.returncode}")
    return "\n".join(parts) if parts else "(no output)"


def _execute_shell(command: str, *, cwd: str | None = None) -> str:
    """Validate and run a shell command with safety checks and timeout enforcement."""
    if not command or not command.strip():
        return "Error: command cannot be empty"
    if _is_blocked(command):
        return "Error: command is not allowed for safety reasons"

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            timeout=_TIMEOUT_SECONDS,
        )
        return _format_result(result)
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {_TIMEOUT_SECONDS} seconds"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def run_command(command: str) -> str:
    """Run a shell command and return its output. Times out after 30 seconds."""
    logger.info("Tool called: run_command: %s", command)
    return _execute_shell(command)


@tool
def run_in_directory(command: str, directory: str) -> str:
    """Run a shell command inside a specific directory. Times out after 30 seconds."""
    logger.info("Tool called: run_in_directory (%s): %s", directory, command)
    if not command or not command.strip():
        return "Error: command cannot be empty"
    if not directory or not directory.strip():
        return "Error: directory cannot be empty"
    if not os.path.exists(directory):
        return f"Error: directory does not exist: {directory}"
    if not os.path.isdir(directory):
        return f"Error: path is not a directory: {directory}"
    return _execute_shell(command, cwd=directory)
