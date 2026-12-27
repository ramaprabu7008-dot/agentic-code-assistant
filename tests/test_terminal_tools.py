import subprocess
import sys
from pathlib import Path

from educosys_claude.agent import tools
from educosys_claude.agent.tools import terminal_tools


def test_terminal_tool_exports():
    assert tools.run_command is terminal_tools.run_command
    assert tools.run_in_directory is terminal_tools.run_in_directory


def test_run_command_validation_and_blocked_commands():
    assert terminal_tools.run_command.invoke({"command": ""}) == "Error: command cannot be empty"
    assert terminal_tools.run_command.invoke({"command": "   "}) == "Error: command cannot be empty"

    for dangerous in ("rm -rf /", "RM -RF /home", "mkfs.ext4 /dev/sda", "dd if=/dev/zero", ":(){:|:&};:"):
        out = terminal_tools.run_command.invoke({"command": dangerous})
        assert out == "Error: command is not allowed for safety reasons"


def test_run_command_stdout_stderr_and_exit_code():
    ok_cmd = f'"{sys.executable}" -c "print(\'hello terminal\')"'
    assert terminal_tools.run_command.invoke({"command": ok_cmd}) == "hello terminal"

    err_cmd = f'"{sys.executable}" -c "import sys; print(\'bad\', file=sys.stderr); sys.exit(2)"'
    err_out = terminal_tools.run_command.invoke({"command": err_cmd})
    assert "STDERR: bad" in err_out
    assert "Exit code: 2" in err_out


def test_run_command_timeout_and_empty_output(monkeypatch):
    no_out_cmd = f'"{sys.executable}" -c "pass"'
    assert terminal_tools.run_command.invoke({"command": no_out_cmd}) == "(no output)"

    monkeypatch.setattr(terminal_tools, "_TIMEOUT_SECONDS", 0.2)
    sleep_cmd = f'"{sys.executable}" -c "import time; time.sleep(2)"'
    timeout_out = terminal_tools.run_command.invoke({"command": sleep_cmd})
    assert timeout_out == "Error: command timed out after 0.2 seconds"


def test_run_in_directory_checks_and_execution(tmp_path: Path):
    assert terminal_tools.run_in_directory.invoke({"command": " ", "directory": str(tmp_path)}) == (
        "Error: command cannot be empty"
    )
    assert terminal_tools.run_in_directory.invoke({"command": "echo hi", "directory": "   "}) == (
        "Error: directory cannot be empty"
    )
    missing = tmp_path / "missing_dir"
    assert terminal_tools.run_in_directory.invoke({"command": "echo hi", "directory": str(missing)}) == (
        f"Error: directory does not exist: {missing}"
    )

    sample_file = tmp_path / "note.txt"
    sample_file.write_text("ok", encoding="utf-8")
    assert terminal_tools.run_in_directory.invoke({"command": "echo hi", "directory": str(sample_file)}) == (
        f"Error: path is not a directory: {sample_file}"
    )

    cwd_cmd = f'"{sys.executable}" -c "import pathlib; print(pathlib.Path.cwd())"'
    out = terminal_tools.run_in_directory.invoke({"command": cwd_cmd, "directory": str(tmp_path)})
    assert Path(out).resolve() == tmp_path.resolve()


def test_run_command_unexpected_exception(monkeypatch):
    def _boom(*args, **kwargs):
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert terminal_tools.run_command.invoke({"command": "echo hi"}) == "Error: spawn failed"
