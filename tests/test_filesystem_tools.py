import os
from pathlib import Path

from code_assistant.agent import tools
from code_assistant.agent.tools import filesystem_tools


def test_filesystem_tool_exports():
    assert tools.write_file is filesystem_tools.write_file
    assert tools.edit_file is filesystem_tools.edit_file
    assert tools.append_file is filesystem_tools.append_file
    assert tools.delete_file is filesystem_tools.delete_file
    assert tools.list_directory is filesystem_tools.list_directory
    assert tools.file_exists is filesystem_tools.file_exists


def test_write_read_append_exists_and_delete(tmp_path: Path):
    target = tmp_path / "nested" / "notes.txt"
    assert filesystem_tools.file_exists.invoke({"file_path": str(target)}) == "False"

    assert filesystem_tools.write_file.invoke({"file_path": str(target), "content": "hello"}) == f"Written to {target}"
    assert filesystem_tools.file_exists.invoke({"file_path": str(target)}) == "True"
    assert filesystem_tools.read_file.invoke({"file_path": str(target)}) == "hello"

    assert (
        filesystem_tools.append_file.invoke({"file_path": str(target), "content": " world"})
        == f"Appended to {target}"
    )
    assert filesystem_tools.read_file.invoke({"file_path": str(target)}) == "hello world"

    assert filesystem_tools.delete_file.invoke({"file_path": str(target)}) == f"Deleted {target}"
    assert not target.exists()


def test_list_directory_and_errors(tmp_path: Path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert filesystem_tools.list_directory.invoke({"directory": str(empty_dir)}) == "(empty directory)"

    (tmp_path / "z.txt").write_text("z", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    listing = filesystem_tools.list_directory.invoke({"directory": str(tmp_path)})
    assert listing == "a.txt\nempty\nz.txt"

    assert filesystem_tools.list_directory.invoke({"directory": " "}) == "Error: directory cannot be empty"
    missing_dir = tmp_path / "nope"
    assert (
        filesystem_tools.list_directory.invoke({"directory": str(missing_dir)})
        == f"Error: directory not found: {missing_dir}"
    )
    assert (
        filesystem_tools.list_directory.invoke({"directory": str(tmp_path / "a.txt")})
        == f"Error: path is not a directory: {tmp_path / 'a.txt'}"
    )


def test_filesystem_validation_binary_and_size_guard(tmp_path: Path, monkeypatch):
    assert filesystem_tools.read_file.invoke({"file_path": "  "}) == "Error: file path cannot be empty"
    assert filesystem_tools.write_file.invoke({"file_path": "", "content": "x"}) == "Error: file path cannot be empty"
    assert filesystem_tools.append_file.invoke({"file_path": "", "content": "x"}) == "Error: file path cannot be empty"
    assert filesystem_tools.delete_file.invoke({"file_path": ""}) == "Error: file path cannot be empty"
    assert filesystem_tools.file_exists.invoke({"file_path": " "}) == "Error: file path cannot be empty"

    missing = tmp_path / "missing.txt"
    assert filesystem_tools.read_file.invoke({"file_path": str(missing)}) == f"Error: file not found: {missing}"
    assert filesystem_tools.append_file.invoke({"file_path": str(missing), "content": "x"}) == (
        f"Error: file not found: {missing}"
    )
    assert filesystem_tools.delete_file.invoke({"file_path": str(missing)}) == f"Error: file not found: {missing}"

    assert filesystem_tools.read_file.invoke({"file_path": str(tmp_path)}) == f"Error: path is not a file: {tmp_path}"
    assert filesystem_tools.append_file.invoke({"file_path": str(tmp_path), "content": "x"}) == (
        f"Error: path is not a file: {tmp_path}"
    )
    assert filesystem_tools.delete_file.invoke({"file_path": str(tmp_path)}) == (
        f"Error: path is not a file (use a directory tool for directories): {tmp_path}"
    )

    binary_file = tmp_path / "bin.dat"
    binary_file.write_bytes(b"\xff\xfe\x00\x80")
    assert filesystem_tools.read_file.invoke({"file_path": str(binary_file)}) == (
        f"Error: file is not valid UTF-8 text: {binary_file}"
    )

    big_file = tmp_path / "big.txt"
    big_file.write_text("small", encoding="utf-8")
    monkeypatch.setattr(os.path, "getsize", lambda _p: filesystem_tools._MAX_FILE_SIZE_BYTES + 1)
    assert "Error: file too large" in filesystem_tools.read_file.invoke({"file_path": str(big_file)})


def test_edit_file_diff_and_read_file_line_ranges(tmp_path: Path):
    target = tmp_path / "sample.py"
    target.write_text("alpha\nbeta\ngamma\nbeta\n", encoding="utf-8")

    # Line-sliced read returns numbered lines while preserving default raw read
    sliced = filesystem_tools.read_file.invoke({"file_path": str(target), "start_line": 2, "end_line": 3})
    assert "   2 | beta" in sliced
    assert "   3 | gamma" in sliced
    assert "alpha" not in sliced

    # Missing target fails cleanly
    assert "old_text not found" in filesystem_tools.edit_file.invoke(
        {"file_path": str(target), "old_text": "missing", "new_text": "x"}
    )

    # Ambiguous multiple occurrences require replace_all=True or more context
    assert "matched 2 times" in filesystem_tools.edit_file.invoke(
        {"file_path": str(target), "old_text": "beta", "new_text": "delta"}
    )

    # Unique match replaces once and returns a unified diff
    res = filesystem_tools.edit_file.invoke(
        {"file_path": str(target), "old_text": "alpha\nbeta", "new_text": "alpha\nBETA"}
    )
    assert "1 replacement" in res
    assert "-beta" in res
    assert "+BETA" in res
    assert target.read_text(encoding="utf-8") == "alpha\nBETA\ngamma\nbeta\n"

    # replace_all replaces all matches cleanly
    res_all = filesystem_tools.edit_file.invoke(
        {"file_path": str(target), "old_text": "gamma", "new_text": "GAMMA", "replace_all": True}
    )
    assert "1 replacement(s)" in res_all
    assert "GAMMA" in target.read_text(encoding="utf-8")
