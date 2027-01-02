import asyncio
import json
from pathlib import Path

from code_assistant.mcp import client as mcp_client
from code_assistant.mcp import config as mcp_config


def test_mcp_package_and_adapter_importable():
    from langchain_mcp_adapters.client import MultiServerMCPClient

    import code_assistant.mcp as mcp_pkg

    assert mcp_pkg is not None
    assert MultiServerMCPClient is not None


def test_mcp_servers_json_valid():
    config_path = Path(__file__).resolve().parent.parent / "code_assistant" / "mcp_servers.json"
    assert config_path.is_file()

    data = json.loads(config_path.read_text(encoding="utf-8"))
    assert "mcp_servers" in data

    github = data["mcp_servers"]["github"]
    assert github["command"] == "npx"
    assert github["args"] == ["-y", "@modelcontextprotocol/server-github"]
    assert github["env"]["GITHUB_PERSONAL_ACCESS_TOKEN"] == "${GITHUB_TOKEN}"
    assert github["transport"] == "stdio"

    playwright = data["mcp_servers"]["playwright"]
    assert playwright["command"] == "npx"
    assert playwright["args"] == ["-y", "@playwright/mcp@latest"]
    assert playwright["transport"] == "stdio"
    assert {"browser_navigate", "browser_snapshot", "browser_click"} <= set(playwright["enabled_tools"])

    filesystem = data["mcp_servers"]["filesystem"]
    assert filesystem["command"] == "npx"
    assert filesystem["args"] == ["-y", "@modelcontextprotocol/server-filesystem", "${CWD}"]
    assert filesystem["transport"] == "stdio"
    assert {"edit_file", "directory_tree", "search_files"} <= set(filesystem["enabled_tools"])


def test_load_mcp_configs_resolves_env_vars(monkeypatch, tmp_path: Path):
    cfg_file = tmp_path / "mcp_servers.json"
    cfg_file.write_text(
        json.dumps(
            {
                "mcp_servers": {
                    "github": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-github"],
                        "env": {
                            "GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_TOKEN}",
                            "MISSING_VAR": "${UNSET_TOKEN}",
                        },
                        "transport": "stdio",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("GITHUB_TOKEN", 'ghp_test\\"value')
    monkeypatch.delenv("UNSET_TOKEN", raising=False)

    loaded = mcp_config.load_mcp_configs(config_path=cfg_file)
    assert loaded["github"]["env"]["GITHUB_PERSONAL_ACCESS_TOKEN"] == 'ghp_test\\"value'
    assert loaded["github"]["env"]["MISSING_VAR"] == ""


def test_load_mcp_configs_handles_missing_file(tmp_path: Path):
    assert mcp_config.load_mcp_configs(config_path=tmp_path / "missing.json") == {}


def test_load_mcp_configs_resolves_cwd_dynamically(monkeypatch, tmp_path: Path):
    dir_one = tmp_path / "project_one"
    dir_two = tmp_path / "project_two"
    dir_one.mkdir()
    dir_two.mkdir()

    cfg_file = tmp_path / "mcp_servers.json"
    cfg_file.write_text(
        json.dumps(
            {
                "mcp_servers": {
                    "filesystem": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem", "${CWD}"],
                        "transport": "stdio",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("CWD", raising=False)
    monkeypatch.chdir(dir_one)
    loaded_one = mcp_config.load_mcp_configs(config_path=cfg_file)
    assert loaded_one["filesystem"]["args"][-1] == str(dir_one)

    monkeypatch.chdir(dir_two)
    loaded_two = mcp_config.load_mcp_configs(config_path=cfg_file)
    assert loaded_two["filesystem"]["args"][-1] == str(dir_two)

    monkeypatch.setenv("CWD", str(tmp_path))
    loaded_override = mcp_config.load_mcp_configs(config_path=cfg_file)
    assert loaded_override["filesystem"]["args"][-1] == str(tmp_path)


def test_get_mcp_tools_empty_configs(monkeypatch):
    monkeypatch.setattr(mcp_config, "load_mcp_configs", lambda: {})
    monkeypatch.setattr(mcp_client, "load_mcp_configs", lambda: {})

    def fail_if_called(_configs):
        raise AssertionError("MultiServerMCPClient should not be initialized when no servers are configured")

    monkeypatch.setattr(mcp_client, "MultiServerMCPClient", fail_if_called)
    assert asyncio.run(mcp_client.get_mcp_tools()) == []


def test_get_mcp_tools_fetches_tools_from_client(monkeypatch):
    sample_configs = {
        "github": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_dummy"},
            "transport": "stdio",
        }
    }
    captured = {}

    class FakeClient:
        def __init__(self, connections):
            captured["connections"] = connections

        async def get_tools(self):
            return ["fake_github_tool_1", "fake_github_tool_2"]

    monkeypatch.setattr(mcp_client, "load_mcp_configs", lambda: sample_configs)
    monkeypatch.setattr(mcp_client, "MultiServerMCPClient", FakeClient)

    tools = asyncio.run(mcp_client.get_mcp_tools())
    assert captured["connections"] == sample_configs
    assert tools == ["fake_github_tool_1", "fake_github_tool_2"]


def test_get_mcp_tools_respects_enabled_tools_filter(monkeypatch):
    from types import SimpleNamespace

    sample_configs = {
        "github": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_dummy"},
            "transport": "stdio",
            "enabled_tools": ["get_file_contents", "search_code"],
        }
    }
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, connections):
            captured["connections"] = connections

        async def get_tools(self, *, server_name=None):
            assert server_name == "github"
            return [
                SimpleNamespace(name="get_file_contents"),
                SimpleNamespace(name="merge_pull_request"),
                SimpleNamespace(name="search_code"),
            ]

    monkeypatch.setattr(mcp_client, "load_mcp_configs", lambda: sample_configs)
    monkeypatch.setattr(mcp_client, "MultiServerMCPClient", FakeClient)

    tools = asyncio.run(mcp_client.get_mcp_tools())
    assert "enabled_tools" not in captured["connections"]["github"]
    assert [t.name for t in tools] == ["get_file_contents", "search_code"]


def test_open_mcp_tools_keeps_sessions_and_handles_partial_failure(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    sample_configs = {
        "playwright": {
            "command": "npx",
            "args": ["-y", "@playwright/mcp@latest"],
            "transport": "stdio",
            "enabled_tools": ["browser_navigate", "browser_snapshot"],
        },
        "broken": {
            "command": "npx",
            "args": ["-y", "@example/broken"],
            "transport": "stdio",
        },
    }
    session_state = {"entered": [], "exited": []}

    class FakeClient:
        def __init__(self, connections):
            assert "enabled_tools" not in connections["playwright"]

        @asynccontextmanager
        async def session(self, server_name):
            if server_name == "broken":
                raise RuntimeError("offline server")
            session_state["entered"].append(server_name)
            try:
                yield f"session:{server_name}"
            finally:
                session_state["exited"].append(server_name)

    async def fake_load_mcp_tools(session, *, server_name=None):
        assert session == f"session:{server_name}"
        return [
            SimpleNamespace(name="browser_navigate"),
            SimpleNamespace(name="browser_snapshot"),
            SimpleNamespace(name="browser_drag"),
        ]

    monkeypatch.setattr(mcp_client, "load_mcp_configs", lambda: sample_configs)
    monkeypatch.setattr(mcp_client, "MultiServerMCPClient", FakeClient)
    monkeypatch.setattr(mcp_client, "load_mcp_tools", fake_load_mcp_tools)

    async def _run():
        async with mcp_client.open_mcp_tools() as tools:
            assert session_state["entered"] == ["playwright"]
            assert session_state["exited"] == []
            assert [t.name for t in tools] == ["browser_navigate", "browser_snapshot"]
        assert session_state["exited"] == ["playwright"]

    asyncio.run(_run())
