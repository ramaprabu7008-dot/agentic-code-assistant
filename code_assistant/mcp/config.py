from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=False)
_PACKAGE_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
if _PACKAGE_ENV.is_file():
    load_dotenv(dotenv_path=_PACKAGE_ENV, override=False)

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "mcp_servers.json"
_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _resolve_env_vars(value: Any, *, defaults: dict[str, str] | None = None) -> Any:
    """Recursively substitute ${VAR} placeholders in strings, lists, and dicts."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            return (defaults or {}).get(var_name, "")

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [_resolve_env_vars(item, defaults=defaults) for item in value]
    if isinstance(value, dict):
        return {key: _resolve_env_vars(val, defaults=defaults) for key, val in value.items()}
    return value


def load_mcp_configs(config_path: Path | None = None) -> dict[str, Any]:
    """Return mcp_servers dict from mcp_servers.json with env vars and ${CWD} resolved."""
    target = config_path if config_path is not None else _CONFIG_PATH
    if not target.is_file():
        return {}

    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}

    resolved = _resolve_env_vars(raw, defaults={"CWD": str(Path.cwd())})
    servers = resolved.get("mcp_servers", {})
    return servers if isinstance(servers, dict) else {}
