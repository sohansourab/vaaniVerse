"""Offline reliability tests for LLM providers (retries, timeouts, usage)."""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

import reasoning.generator as generator
from core.exceptions import LLMInferenceError
from reasoning.generator import (
    Generator,
    GroqProvider,
    OllamaProvider,
)
from reasoning.prompter import PromptPackage
from retrieval.vector_store import RetrievedChunk


def _request() -> httpx.Request:
    return httpx.Request("POST", "http://test.local/api")


def _http_status_error(status: int) -> httpx.HTTPStatusError:
    request = _request()
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(
        f"HTTP {status}", request=request, response=response
    )


class _OllamaResp:
    def __init__(self, data: dict, status: int = 200):
        self._data = data
        self._status = status

    def raise_for_status(self) -> None:
        if self._status >= 400:
            raise _http_status_error(self._status)

    def json(self) -> dict:
        return self._data


def _package() -> PromptPackage:
    chunk = RetrievedChunk(
        chunk_id="doc_p1_0",
        text="Rama is the hero of the Ramayana.",
        score=0.91,
        metadata={"source": "book.pdf", "page_number": 1, "script": "roman"},
    )
    return PromptPackage(
        system_prompt="SYS",
        user_prompt="USER",
        context_chunks=[chunk],
        query="who is rama",
    )


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    monkeypatch.setattr(generator, "_sleep", lambda seconds: None)
    # Keep defaults isolated from the developer's shell environment.
    for name in ("LLM_TIMEOUT_S", "LLM_MAX_RETRIES", "LLM_RETRY_BACKOFF_S"):
        monkeypatch.setenv(name, {
            "LLM_TIMEOUT_S": "120.0",
            "LLM_MAX_RETRIES": "2",
            "LLM_RETRY_BACKOFF_S": "0.5",
        }[name])


def _groq_client(script: list[object]):
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    completions = SimpleNamespace(create=create)
    chat = SimpleNamespace(completions=completions)
    return SimpleNamespace(chat=chat), calls


def _groq_response(text: str, *, prompt_tokens=None, completion_tokens=None):
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text),
        finish_reason="stop",
    )
    return SimpleNamespace(choices=[choice], usage=usage)


# ── OllamaProvider ──────────────────────────────────────────────────────────────

def test_ollama_retries_timeout_and_503_then_reports_usage(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "7.5")
    sleeps: list[float] = []
    monkeypatch.setattr(generator, "_sleep", lambda s: sleeps.append(s))

    seen_timeouts: list[float] = []
    responses = [
        httpx.ReadTimeout("timed out", request=_request()),
        _OllamaResp({}, status=503),
        _OllamaResp({
            "message": {"content": "recovered"},
            "prompt_eval_count": 11,
            "eval_count": 7,
        }),
    ]

    def fake_post(url, json=None, timeout=None, **kwargs):
        seen_timeouts.append(timeout)
        item = responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(generator.httpx, "post", fake_post)
    provider = OllamaProvider(base_url="http://localhost:11434", model="m")
    gen = Generator(provider="ollama")
    gen._providers["ollama"] = provider

    resp = gen.generate(_package())

    assert resp.answer == "recovered"
    assert resp.prompt_tokens == 11
    assert resp.completion_tokens == 7
    assert seen_timeouts == [7.5, 7.5, 7.5]
    assert len(sleeps) == 2


@pytest.mark.parametrize("status", [400, 404])
def test_ollama_does_not_retry_client_errors(monkeypatch, status):
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    sleeps: list[float] = []
    monkeypatch.setattr(generator, "_sleep", lambda s: sleeps.append(s))
    calls = 0

    def fake_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _OllamaResp({}, status=status)

    monkeypatch.setattr(generator.httpx, "post", fake_post)
    provider = OllamaProvider(base_url="http://localhost:11434", model="m")

    with pytest.raises(LLMInferenceError) as exc:
        provider.generate("q")

    assert calls == 1
    assert sleeps == []
    assert exc.value.details["attempts"] == 1
    assert exc.value.details["error_type"] == f"HTTP {status}"


def test_ollama_exhausting_retries_raises_after_max_attempts(monkeypatch, caplog):
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    sleeps: list[float] = []
    monkeypatch.setattr(generator, "_sleep", lambda s: sleeps.append(s))
    calls = 0

    def fake_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _OllamaResp({}, status=503)

    monkeypatch.setattr(generator.httpx, "post", fake_post)
    provider = OllamaProvider(base_url="http://localhost:11434", model="m")

    with pytest.raises(LLMInferenceError) as exc:
        provider.generate("q")

    assert calls == 3
    assert len(sleeps) == 2
    assert exc.value.details["attempts"] == 3
    assert exc.value.details["max_attempts"] == 3
    assert exc.value.details["error_type"] == "HTTP 503"

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "provider=ollama" in msg and "model=m" in msg and "attempt=1/3" in msg
        for msg in messages
    )
    assert any(
        "attempt=3/3" in msg and "HTTP 503" in msg for msg in messages
    )


# ── GroqProvider ────────────────────────────────────────────────────────────────

def test_groq_passes_timeout_retries_transient_and_reports_usage(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "9.5")
    sleeps: list[float] = []
    monkeypatch.setattr(generator, "_sleep", lambda s: sleeps.append(s))

    client, calls = _groq_client([
        _http_status_error(429),
        httpx.ConnectTimeout("connect timeout", request=_request()),
        _groq_response("groq recovered", prompt_tokens=23, completion_tokens=9),
    ])
    monkeypatch.setattr(generator, "Groq", lambda api_key=None: client)
    provider = GroqProvider(api_key="k", model="qwen/qwen3.8-27b")
    gen = Generator(provider="groq")
    gen._providers["groq"] = provider

    resp = gen.generate(_package())

    assert resp.answer == "groq recovered"
    assert resp.prompt_tokens == 23
    assert resp.completion_tokens == 9
    assert len(calls) == 3
    assert [call["timeout"] for call in calls] == [9.5, 9.5, 9.5]
    assert len(sleeps) == 2


@pytest.mark.parametrize("status", [400, 401, 403])
def test_groq_does_not_retry_auth_or_bad_request(monkeypatch, status):
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    sleeps: list[float] = []
    monkeypatch.setattr(generator, "_sleep", lambda s: sleeps.append(s))
    client, calls = _groq_client([_http_status_error(status)])
    monkeypatch.setattr(generator, "Groq", lambda api_key=None: client)
    provider = GroqProvider(api_key="k", model="m")

    with pytest.raises(LLMInferenceError) as exc:
        provider.generate("hi")

    assert len(calls) == 1
    assert sleeps == []
    assert exc.value.details["attempts"] == 1
    assert exc.value.details["error_type"] == f"HTTP {status}"


def test_groq_exhausting_retries_raises_after_max_attempts(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    sleeps: list[float] = []
    monkeypatch.setattr(generator, "_sleep", lambda s: sleeps.append(s))
    client, calls = _groq_client([
        httpx.ReadTimeout("read timeout", request=_request()),
        httpx.ReadTimeout("read timeout", request=_request()),
    ])
    monkeypatch.setattr(generator, "Groq", lambda api_key=None: client)
    provider = GroqProvider(api_key="k", model="m")

    with pytest.raises(LLMInferenceError) as exc:
        provider.generate("hi")

    assert len(calls) == 2
    assert len(sleeps) == 1
    assert exc.value.details["attempts"] == 2
    assert exc.value.details["max_attempts"] == 2


# ── Configurable fallbacks ──────────────────────────────────────────────────────

def test_invalid_or_non_positive_retry_settings_fall_back(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "-5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "-1")
    monkeypatch.setenv("LLM_RETRY_BACKOFF_S", "0")

    assert generator._resolve_timeout_s() == 120.0
    assert generator._resolve_max_retries() == 2
    assert generator._resolve_retry_backoff_s() == 0.5
