from __future__ import annotations

import difflib
import os

from langchain.tools import tool

from code_assistant.guardrails.policies import validate_file_path_safety
from code_assistant.observability.logger import get_logger

logger = get_logger(__name__)

_MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
_MAX_LINE_WINDOW = 250


def _validate_existing_file(file_path: str, *, non_file_msg: str | None = None) -> str | None:
    """Validate that file_path is safe and points to an existing regular file."""
    if not file_path or not file_path.strip():
        return "Error: file path cannot be empty"
    safety = validate_file_path_safety(file_path, allow_outside_workspace=True)
    if not safety.allowed:
        return f"Error: {safety.reason}"
    if not os.path.exists(file_path):
        return f"Error: file not found: {file_path}"
    if not os.path.isfile(file_path):
        return non_file_msg or f"Error: path is not a file: {file_path}"
    return None


@tool
def read_file(file_path: str, start_line: int | None = None, end_line: int | None = None) -> str:
    """Read a UTF-8 file, optionally sliced to a numbered line range (start_line..end_line)."""
    logger.info("Tool called (filesystem): read_file %s", file_path)
    err = _validate_existing_file(file_path)
    if err:
        return err

    size = os.path.getsize(file_path)
    if size > _MAX_FILE_SIZE_BYTES:
        return f"Error: file too large ({size} bytes). Max allowed is {_MAX_FILE_SIZE_BYTES} bytes"

    try:
        with open(file_path, encoding="utf-8") as handle:
            content = handle.read()
    except UnicodeDecodeError:
        return f"Error: file is not valid UTF-8 text: {file_path}"
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"

    if start_line is None and end_line is None:
        return content

    lines = content.splitlines()
    if not lines:
        return f"File is empty: {file_path}"

    safe_start = max(1, int(start_line or 1))
    requested_end = max(safe_start, int(end_line or (safe_start + _MAX_LINE_WINDOW - 1)))
    safe_end = min(len(lines), requested_end, safe_start + _MAX_LINE_WINDOW - 1)
    if safe_start > len(lines):
        return f"Error: start_line {safe_start} exceeds file length ({len(lines)} lines)."

    numbered = [f"{idx:4d} | {lines[idx - 1]}" for idx in range(safe_start, safe_end + 1)]
    return f"File: {file_path} (lines {safe_start}-{safe_end} of {len(lines)})\n" + "\n".join(numbered)


@tool
def write_file(file_path: str, content: str) -> str:
    """Write content to a file, creating it and any parent directories if needed."""
    logger.info("Tool called (filesystem): write_file %s", file_path)
    if not file_path or not file_path.strip():
        return "Error: file path cannot be empty"
    safety = validate_file_path_safety(file_path, allow_outside_workspace=True)
    if not safety.allowed:
        return f"Error: {safety.reason}"

    try:
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return f"Written to {file_path}"
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def edit_file(file_path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Apply a targeted search-and-replace edit to an existing UTF-8 file and return a unified diff."""
    logger.info("Tool called (filesystem): edit_file %s", file_path)
    err = _validate_existing_file(file_path)
    if err:
        return err
    if not old_text:
        return "Error: old_text cannot be empty"

    try:
        with open(file_path, encoding="utf-8") as handle:
            original = handle.read()
    except UnicodeDecodeError:
        return f"Error: file is not valid UTF-8 text: {file_path}"
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"

    occurrences = original.count(old_text)
    if occurrences == 0:
        return f"Error: old_text not found in {file_path}. Read the file first and match exact text."
    if occurrences > 1 and not replace_all:
        return (
            f"Error: old_text matched {occurrences} times in {file_path}. "
            "Include surrounding context lines or set replace_all=True."
        )

    updated = original.replace(old_text, new_text) if replace_all else original.replace(old_text, new_text, 1)
    try:
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write(updated)
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"

    diff = "\n".join(
        difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            lineterm="",
            n=2,
        )
    )
    count_msg = f"{occurrences} replacement(s)" if replace_all else "1 replacement"
    return f"Edited {file_path} ({count_msg}):\n{diff}" if diff else f"Edited {file_path} (no diff)."


@tool
def append_file(file_path: str, content: str) -> str:
    """Append content to an existing file."""
    logger.info("Tool called (filesystem): append_file %s", file_path)
    err = _validate_existing_file(file_path)
    if err:
        return err

    try:
        with open(file_path, "a", encoding="utf-8") as handle:
            handle.write(content)
        return f"Appended to {file_path}"
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def delete_file(file_path: str) -> str:
    """Delete a file."""
    logger.info("Tool called (filesystem): delete_file %s", file_path)
    err = _validate_existing_file(
        file_path,
        non_file_msg=f"Error: path is not a file (use a directory tool for directories): {file_path}",
    )
    if err:
        return err

    try:
        os.remove(file_path)
        return f"Deleted {file_path}"
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def list_directory(directory: str) -> str:
    """List files and subdirectories inside a directory."""
    logger.info("Tool called (filesystem): list_directory %s", directory)
    if not directory or not directory.strip():
        return "Error: directory cannot be empty"
    safety = validate_file_path_safety(directory, allow_outside_workspace=True)
    if not safety.allowed:
        return f"Error: {safety.reason}"
    if not os.path.exists(directory):
        return f"Error: directory not found: {directory}"
    if not os.path.isdir(directory):
        return f"Error: path is not a directory: {directory}"

    try:
        entries = os.listdir(directory)
        return "\n".join(sorted(entries)) if entries else "(empty directory)"
    except PermissionError:
        return f"Error: permission denied: {directory}"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def file_exists(file_path: str) -> str:
    """Check whether a file or directory exists."""
    if not file_path or not file_path.strip():
        return "Error: file path cannot be empty"
    return str(os.path.exists(file_path))
