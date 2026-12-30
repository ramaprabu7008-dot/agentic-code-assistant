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
