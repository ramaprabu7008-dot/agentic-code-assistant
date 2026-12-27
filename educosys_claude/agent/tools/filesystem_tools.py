from __future__ import annotations

import os

from langchain.tools import tool

from educosys_claude.observability.logger import get_logger

logger = get_logger(__name__)

_MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def _validate_existing_file(file_path: str, *, non_file_msg: str | None = None) -> str | None:
    """Validate that file_path points to an existing regular file; return error string or None."""
    if not file_path or not file_path.strip():
        return "Error: file path cannot be empty"
    if not os.path.exists(file_path):
        return f"Error: file not found: {file_path}"
    if not os.path.isfile(file_path):
        return non_file_msg or f"Error: path is not a file: {file_path}"
    return None


@tool
def read_file(file_path: str) -> str:
    """Read and return the contents of a file."""
    logger.info("Tool called (filesystem): read_file %s", file_path)
    err = _validate_existing_file(file_path)
    if err:
        return err

    size = os.path.getsize(file_path)
    if size > _MAX_FILE_SIZE_BYTES:
        return f"Error: file too large ({size} bytes). Max allowed is {_MAX_FILE_SIZE_BYTES} bytes"

    try:
        with open(file_path, encoding="utf-8") as handle:
            return handle.read()
    except UnicodeDecodeError:
        return f"Error: file is not valid UTF-8 text: {file_path}"
    except PermissionError:
        return f"Error: permission denied: {file_path}"
    except Exception as exc:
        return f"Error: {exc}"


@tool
def write_file(file_path: str, content: str) -> str:
    """Write content to a file, creating it and any parent directories if needed."""
    logger.info("Tool called (filesystem): write_file %s", file_path)
    if not file_path or not file_path.strip():
        return "Error: file path cannot be empty"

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
