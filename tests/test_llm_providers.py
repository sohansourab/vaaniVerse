"""Unit tests for the LLM provider layer (no real services).

HTTP/SDK calls are monkeypatched, so these tests run fully offline.
"""
from __future__ import annotations

import pytest

from core.exceptions import LLMInferenceError
from reasoning.generator import (
    SUPPORTED_PROVIDERS,
    Generator,
    GroqProvider,
    OllamaProvider,
    ollama_reachable,
)
from reasoning.prompter import PromptPackage
from retrieval.vector_store import RetrievedChunk


# ── helpers ────────────────────────────────────────────────────────────────────

class _FakeResp:
    def __init__(self, data: dict, status: int = 200):
        self._data = data
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._data


def _package() -> PromptPackage:
    chunk = RetrievedChunk(
        chunk_id="doc_p1_0",
        text="Rama is the hero of the Ramayana.",
        score=0.91,
        metadata={"source": "9.nenu-evarini.pdf", "page_number": 1, "script": "roman"},
    )
    return PromptPackage(
        system_prompt="SYS",
        user_prompt="USER",
        context_chunks=[chunk],
        query="who is rama",
    )


# ── OllamaProvider ──────────────────────────────────────────────────────────────

def test_supported_providers_are_ollama_and_groq():
    assert SUPPORTED_PROVIDERS == ("ollama", "groq")


def test_ollama_provider_generate(monkeypatch):
    monkeypatch.delenv("OLLAMA_KEEP_ALIVE", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    captured: dict = {}

    def fake_post(url, json=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        return _FakeResp({"message": {"content": "  hello from ollama  "}})

    monkeypatch.setattr("reasoning.generator.httpx.post", fake_post)

    provider = OllamaProvider(base_url="http://localhost:11434", model="qwen2.5:3b")
    out = provider.generate("who is rama?", system_prompt="SYS")

    assert out == "hello from ollama"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["json"]["stream"] is False
    assert captured["json"]["think"] is False
    assert captured["json"]["model"] == "qwen2.5:3b"
    assert captured["json"]["keep_alive"] == "30m"
    assert "keep_alive" not in captured["json"]["options"]
    assert captured["json"]["options"]["num_ctx"] == 4096
    assert captured["json"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert captured["json"]["messages"][1] == {"role": "user", "content": "who is rama?"}


def test_ollama_provider_keep_alive_and_num_ctx_are_configurable(monkeypatch):
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "2h")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    captured: dict = {}

    def fake_post(url, json=None, timeout=None, **kwargs):
        captured["json"] = json
        return _FakeResp({"message": {"content": "ok"}})

    monkeypatch.setattr("reasoning.generator.httpx.post", fake_post)

    OllamaProvider(base_url="http://localhost:11434", model="m").generate("hi")

    assert captured["json"]["keep_alive"] == "2h"
    assert captured["json"]["options"]["num_ctx"] == 8192
    assert "keep_alive" not in captured["json"]["options"]


def test_ollama_provider_empty_response_raises(monkeypatch):
    monkeypatch.setattr(
        "reasoning.generator.httpx.post",
        lambda *a, **k: _FakeResp({"message": {"content": ""}}),
    )
    with pytest.raises(LLMInferenceError):
        OllamaProvider(base_url="http://localhost:11434", model="m").generate("x")


def test_ollama_provider_connection_error_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("reasoning.generator.httpx.post", boom)
    monkeypatch.setattr("reasoning.generator._sleep", lambda seconds: None)
    with pytest.raises(LLMInferenceError):
        OllamaProvider(base_url="http://localhost:11434", model="m").generate("x")


# ── GroqProvider ────────────────────────────────────────────────────────────────

def test_groq_provider_without_key_raises_on_generate():
    provider = GroqProvider(api_key="")
    assert provider.configured is False
    with pytest.raises(LLMInferenceError):
        provider.generate("hi")


def test_groq_provider_generate(monkeypatch):
    class _Msg:
        content = "groq answer"

    class _Choice:
        message = _Msg()

    class _Completions:
        def create(self, **kwargs):
            return type("_Resp", (), {"choices": [_Choice()]})()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr("reasoning.generator.Groq", lambda api_key=None: _Client())

    provider = GroqProvider(api_key="dummy-key", model="qwen/qwen3.8-27b")
    assert provider.generate("hi", system_prompt="S") == "groq answer"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\x3cthink\x3ereasoning\x3c/think\x3e final answer", "final answer"),
        (
            "\x3cthink\x3ereasoning\x3c/think\x3e "
            "\x3cthink\x3emore reasoning\x3c/think\x3e final answer",
            "final answer",
        ),
        ("unwrapped reasoning\x3c/think\x3e\nfinal answer", "final answer"),
        ("plain answer", "plain answer"),
    ],
)
def test_groq_provider_strips_reasoning_tags(monkeypatch, raw, expected):
    class _Msg:
        content = raw

    class _Choice:
        message = _Msg()

    class _Completions:
        def create(self, **kwargs):
            return type("_Resp", (), {"choices": [_Choice()]})()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr("reasoning.generator.Groq", lambda api_key=None: _Client())

    provider = GroqProvider(api_key="dummy-key", model="qwen/qwen3.8-27b")
    assert provider.generate("hi") == expected


# ── Generator façade ────────────────────────────────────────────────────────────

class _FakeProvider:
    def __init__(self, name: str):
        self.name = name
        self.model_name = f"fake-{name}"

    def generate(self, prompt, **kwargs):
        return f"answer-from-{self.name}"


def test_generator_uses_env_default_provider(monkeypatch):
    gen = Generator(provider="ollama")
    monkeypatch.setattr(gen, "get_provider", lambda name=None: _FakeProvider(name or "ollama"))

    resp = gen.generate(_package())
    assert resp.provider == "ollama"
    assert resp.backend == "ollama"
    assert resp.answer == "answer-from-ollama"
    assert resp.sources_used[0]["source"] == "9.nenu-evarini.pdf"


def test_generator_per_call_override(monkeypatch):
    gen = Generator(provider="ollama")
    monkeypatch.setattr(gen, "get_provider", lambda name=None: _FakeProvider(name or "ollama"))

    resp = gen.generate(_package(), provider="groq")
    assert resp.provider == "groq"
    assert resp.answer == "answer-from-groq"


def test_generator_rejects_unknown_provider():
    gen = Generator(provider="ollama")
    with pytest.raises(LLMInferenceError):
        gen.get_provider("bogus")


# ── ollama_reachable ───────────────────────────────────────────────────────────
# The probe decides whether Ollama is offered as a provider at all, so it must
# answer a plain bool and never raise — including when the host is offline.

def test_ollama_reachable_true_on_200(monkeypatch):
    seen = {}

    def fake_get(url, timeout=None):
        seen["url"] = url
        seen["timeout"] = timeout
        return _FakeResp({"models": []}, status=200)

    monkeypatch.setattr("reasoning.generator.httpx.get", fake_get)

    assert ollama_reachable("http://localhost:11434") is True
    # Trailing slash must not produce a double slash.
    assert seen["url"] == "http://localhost:11434/api/tags"
    assert seen["timeout"] is not None


def test_ollama_reachable_strips_trailing_slash(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "reasoning.generator.httpx.get",
        lambda url, timeout=None: seen.update(url=url) or _FakeResp({}, status=200),
    )

    ollama_reachable("http://localhost:11434/")
    assert seen["url"] == "http://localhost:11434/api/tags"


def test_ollama_reachable_false_on_error_status(monkeypatch):
    monkeypatch.setattr(
        "reasoning.generator.httpx.get",
        lambda url, timeout=None: _FakeResp({}, status=500),
    )
    assert ollama_reachable() is False


def test_ollama_reachable_false_when_connection_fails(monkeypatch):
    def boom(url, timeout=None):
        raise ConnectionRefusedError("nothing listening")

    monkeypatch.setattr("reasoning.generator.httpx.get", boom)
    assert ollama_reachable() is False
