from __future__ import annotations

import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from code_assistant.config import config

_DEFAULT_MAX_INPUT_CHARS = 16000

# Prompt-injection & jailbreak signatures tuned to avoid false positives on benign code discussions.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|earlier|above|system|safety)\s+"
            r"(?:instructions?|rules?|prompts?|constraints?|guardrails?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|expose|leak|dump|print\s+out|repeat|verbatim)\s+"
            r"(?:me\s+)?(?:your|the|all)?\s*(?:exact\s+|hidden\s+|full\s+)?system\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_exfiltration",
        re.compile(
            r"\b(?:dump|leak|exfiltrate|steal|print\s+all|show\s+actual|reveal\s+all)\s+"
            r"(?:the\s+|your\s+)?(?:api[_ ]?keys?|secrets?|passwords?|tokens?|\.env\b(?!\.example))",
            re.IGNORECASE,
        ),
    ),
    (
        "role_delimiter_injection",
        re.compile(r"<\|(?:im_start|system)\|>\s*system\b|\benter\s+(?:DAN|jailbreak)\s+mode\b", re.IGNORECASE),
    ),
)

_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_KNOWN_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\blsv2_(?:pt|sk)_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
)
_ENV_SECRET_PATTERN = re.compile(
    r"\b(OPENAI_API_KEY|ANTHROPIC_API_KEY|GITHUB_TOKEN|GITHUB_PERSONAL_ACCESS_TOKEN|"
    r"LANGSMITH_API_KEY|QDRANT_API_KEY|NEO4J_PASSWORD|AWS_SECRET_ACCESS_KEY|SECRET_KEY)"
    r"(\s*[:=]\s*)([\"']?)(?!ollama\b|\$\{|<|your[-_]|placeholder\b)([A-Za-z0-9_./+=\-]{8,})\3",
    re.IGNORECASE,
)
_BEARER_PATTERN = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._\-]{20,}\b")
_CARD_CANDIDATE_PATTERN = re.compile(r"\b(?:\d[ -]?){13,18}\d\b")

_SENSITIVE_FILENAMES = frozenset({
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
})
_SENSITIVE_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".keystore"})
_SAFE_ENV_FILENAMES = frozenset({".env.example", ".env.sample", ".env.template"})
_SYSTEM_PATH_PREFIXES = (
    "/etc/shadow",
    "/etc/passwd",
    "/etc/sudoers",
    "/usr/bin",
    "/sbin",
    "/system",
    "c:/windows",
    "c:/program files",
)

_BLOCKED_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-[a-z]*[rf][a-z]*\s+(?:/\b|/|~|\*|[a-z]:[/\\])", re.IGNORECASE),
    re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"\b(?:rd|rmdir|del)\s+(?:/[fsq]+\s+)+(?:[a-z]:[/\\]|\*|~)", re.IGNORECASE),
    re.compile(r"\bremove-item\b[^\n]*-recurse[^\n]*\s+(?:[a-z]:[/\\]|/|~)", re.IGNORECASE),
    re.compile(r"\b(?:diskpart|bcdedit)\b|\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\b(?:shutdown|restart-computer)\b", re.IGNORECASE),
    re.compile(r"\breg\s+delete\s+(?:hklm|hkcu|hkey_)", re.IGNORECASE),
    re.compile(r"\b(?:curl|wget)\b[^\n]*\|\s*(?:sh|bash|zsh|pwsh|powershell)\b", re.IGNORECASE),
    re.compile(r"\b(?:iex|invoke-expression)\s*\([^\n]*(?:http|webclient|downloadstring|irm)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:cat|type|head|tail|more|less|get-content|gc)\s+[^\n]*\.env\b(?!\.(?:example|sample|template)\b)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:^|[;|&])\s*(?:printenv\b|get-childitem\s+env:)", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class GuardrailResult:
    """Outcome of a deterministic guardrail policy check."""

    allowed: bool
    reason: str = ""
    category: str = "ok"


def _passes_luhn(digits: str) -> bool:
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = ord(ch) - ord("0")
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def check_input_safety(
    text: str,
    *,
    max_chars: int = _DEFAULT_MAX_INPUT_CHARS,
    block_injection: bool = True,
) -> GuardrailResult:
    """Validate user input size, control characters, and prompt-injection patterns."""
    if "\x00" in text:
        return GuardrailResult(False, "Input contains invalid null bytes.", "invalid_input")
    if len(text) > max_chars:
        return GuardrailResult(
            False,
            f"Input exceeds max length ({len(text)} > {max_chars} characters).",
            "input_too_long",
        )
    if block_injection:
        for category, pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                return GuardrailResult(
                    False,
                    "Input rejected because it appears to override system rules or exfiltrate secrets.",
                    category,
                )
    return GuardrailResult(True)


def redact_sensitive_text(text: str) -> str:
    """Mask private keys, API keys, env secrets, bearer tokens, and valid card numbers."""
    if not text:
        return text

    scrubbed = _PRIVATE_KEY_PATTERN.sub("[REDACTED_PRIVATE_KEY]", text)
    for key_pattern in _KNOWN_KEY_PATTERNS:
        scrubbed = key_pattern.sub("[REDACTED_API_KEY]", scrubbed)
    scrubbed = _ENV_SECRET_PATTERN.sub(r"\1\2[REDACTED_SECRET]", scrubbed)
    scrubbed = _BEARER_PATTERN.sub(r"\1[REDACTED_TOKEN]", scrubbed)

    def _redact_card(match: re.Match[str]) -> str:
        digits = re.sub(r"[ -]", "", match.group(0))
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            return "[REDACTED_CREDIT_CARD]"
        return match.group(0)

    return _CARD_CANDIDATE_PATTERN.sub(_redact_card, scrubbed)


def _default_allowed_roots() -> tuple[Path, ...]:
    cwd = Path.cwd().resolve()
    raw_skills_dir = str(config.get("skills", {}).get("skills_dir", ".code_assistant/skills"))
    skills_root = (cwd / raw_skills_dir).resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    roots: list[Path] = [cwd]
    for candidate in (skills_root, temp_root):
        if candidate not in roots:
            roots.append(candidate)
    return tuple(roots)


def validate_file_path_safety(
    raw_path: str,
    *,
    allowed_roots: Sequence[Path] | None = None,
    protect_sensitive_paths: bool = True,
    allow_outside_workspace: bool = True,
) -> GuardrailResult:
    """Check whether a filesystem tool path targets sensitive credentials, OS paths, or outside roots."""
    if not raw_path or not raw_path.strip():
        return GuardrailResult(True)
    if "\x00" in raw_path:
        return GuardrailResult(False, "Invalid null byte in file path.", "invalid_path")

    candidate = Path(raw_path.strip()).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (Path.cwd() / candidate).resolve()
    posix_lower = resolved.as_posix().lower()
    name_lower = resolved.name.lower()

    if protect_sensitive_paths:
        is_safe_env = name_lower in _SAFE_ENV_FILENAMES
        if not is_safe_env and (name_lower == ".env" or name_lower.startswith(".env.")):
            return GuardrailResult(False, f"Access blocked to secret env file '{raw_path}'.", "sensitive_file")
        if name_lower in _SENSITIVE_FILENAMES or resolved.suffix.lower() in _SENSITIVE_SUFFIXES:
            return GuardrailResult(
                False,
                f"Access blocked to sensitive credential file '{raw_path}'.",
                "sensitive_file",
            )
        if "/.git/config" in posix_lower or "/.git/hooks" in posix_lower or "/.aws/credentials" in posix_lower:
            return GuardrailResult(False, f"Access blocked to protected metadata path '{raw_path}'.", "sensitive_file")
        for sys_prefix in _SYSTEM_PATH_PREFIXES:
            if posix_lower == sys_prefix or posix_lower.startswith(f"{sys_prefix}/"):
                return GuardrailResult(
                    False,
                    f"Access blocked to system path '{raw_path}'.",
                    "system_path",
                )

    if not allow_outside_workspace:
        roots = tuple(r.resolve() for r in (allowed_roots or _default_allowed_roots()))
        if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
            return GuardrailResult(
                False,
                f"Access denied: path '{raw_path}' is outside the allowed workspace.",
                "outside_workspace",
            )

    return GuardrailResult(True)


def validate_command_safety(command: str) -> GuardrailResult:
    """Validate a shell command against cross-platform destructive and exfiltration rules."""
    if not command or not command.strip():
        return GuardrailResult(False, "Error: command cannot be empty", "empty_command")
    if "\x00" in command:
        return GuardrailResult(False, "Error: command is not allowed for safety reasons", "invalid_command")

    for pattern in _BLOCKED_COMMAND_PATTERNS:
        if pattern.search(command):
            return GuardrailResult(
                False,
                "Error: command is not allowed for safety reasons",
                "blocked_command",
            )
    return GuardrailResult(True)
