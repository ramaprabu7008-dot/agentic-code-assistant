import subprocess
import urllib.error

from code_assistant.llm import factory


def test_ensure_ollama_running_skips_remote_and_already_running(monkeypatch):
    spawned: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd))

    assert factory.ensure_ollama_running("https://ollama.example.com") is True
    assert spawned == []

    monkeypatch.setattr(factory, "_is_ollama_reachable", lambda url, timeout=1.5: True)
    assert factory.ensure_ollama_running("http://localhost:11434") is True
    assert spawned == []


def test_ensure_ollama_running_auto_starts_detached(monkeypatch):
    calls = {"checks": 0}
    spawned: list[list[str]] = []

    def _fake_reachable(url: str, *, timeout: float = 1.5) -> bool:
        calls["checks"] += 1
        return calls["checks"] >= 3

    monkeypatch.setattr(factory, "_is_ollama_reachable", _fake_reachable)
    monkeypatch.setattr(factory, "_find_ollama_binary", lambda: "/usr/bin/ollama")
    monkeypatch.setattr(factory.time, "sleep", lambda _secs: None)

    class _FakeProc:
        pass

    def _fake_popen(cmd, **kwargs):
        spawned.append(cmd)
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    assert factory.ensure_ollama_running("http://127.0.0.1:11434", wait_seconds=2.0) is True
    assert spawned == [["/usr/bin/ollama", "serve"]]


def test_ensure_ollama_running_handles_missing_binary_and_spawn_error(monkeypatch):
    monkeypatch.setattr(factory, "_is_ollama_reachable", lambda url, timeout=1.5: False)
    monkeypatch.setattr(factory, "_find_ollama_binary", lambda: None)
    assert factory.ensure_ollama_running("http://localhost:11434") is False

    monkeypatch.setattr(factory, "_find_ollama_binary", lambda: "/usr/bin/ollama")

    def _boom(*args, **kwargs):
        raise OSError("cannot spawn")

    monkeypatch.setattr(subprocess, "Popen", _boom)
    assert factory.ensure_ollama_running("http://localhost:11434") is False


def test_is_ollama_reachable_handles_url_error(monkeypatch):
    def _fail(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(factory.urllib.request, "urlopen", _fail)
    assert factory._is_ollama_reachable("http://localhost:11434") is False


def test_get_llm_forwards_ollama_performance_options(monkeypatch):
    import langchain_ollama

    captured: dict[str, object] = {}

    class _FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(langchain_ollama, "ChatOllama", _FakeChatOllama)
    monkeypatch.setattr(factory, "ensure_ollama_running", lambda _url=None: True)
    monkeypatch.setitem(factory.config["llm"], "provider", "ollama")
    monkeypatch.setitem(factory.config["llm"], "model", "qwen3:4b")
    monkeypatch.setitem(factory.config["llm"], "reasoning", False)
    monkeypatch.setitem(factory.config["llm"], "num_ctx", 4096)
    monkeypatch.setitem(factory.config["llm"], "keep_alive", "15m")

    factory.get_llm()
    assert captured["model"] == "qwen3:4b"
    assert captured["reasoning"] is False
    assert captured["num_ctx"] == 4096
    assert captured["keep_alive"] == "15m"
