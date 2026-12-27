"""Step 8 tests: per-call provider token usage and /query stage latency.

Everything here is offline: LLM providers and the vector store are fakes.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import api.main as m
import core.security as security
import reasoning.generator as generator
from reasoning.generator import Generator, ProviderOutput
from reasoning.prompter import PromptPackage
from retrieval.vector_store import RetrievedChunk


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(security, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="doc_p1_0",
        text="Rama is the hero of the Ramayana.",
        score=0.91,
        metadata={"source": "book.pdf", "page_number": 1, "script": "roman"},
    )


def _package(query: str, *, user_prompt: str | None = None) -> PromptPackage:
    return PromptPackage(
        system_prompt="SYS",
        user_prompt=user_prompt if user_prompt is not None else f"USER:{query}",
        context_chunks=[_chunk()],
        query=query,
    )


# ── per-call token usage ──────────────────────────────────────────────────────

class _SharedStateProvider:
    """
    Simulates a provider with shared mutable usage fields plus per-call results.

    The shared fields are deliberately overwritten by concurrent calls; the
    Generator must use the per-call ProviderOutput instead.
    """

    name = "ollama"
    model_name = "fake-concurrent"

    def __init__(self):
        self._barrier = threading.Barrier(2)
        self.last_prompt_tokens: int | None = None
        self.last_completion_tokens: int | None = None

    def generate(self, prompt, **kwargs):
        usages = {
            "USER:one": (111, 17),
            "USER:two": (222, 23),
        }
        prompt_tokens, completion_tokens = usages[prompt]
        self.last_prompt_tokens = prompt_tokens
        self.last_completion_tokens = completion_tokens
        self._barrier.wait(timeout=5)
        # Make the two calls finish in opposite order to force any shared-state
        # implementation to observe the wrong values.
        if prompt == "USER:one":
            time.sleep(0.05)
        return ProviderOutput(
            f"answer:{prompt}",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def test_concurrent_calls_on_shared_provider_do_not_overwrite_tokens():
    provider = _SharedStateProvider()
    gen = Generator(provider="ollama")
    gen._providers["ollama"] = provider

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(gen.generate, _package("q1", user_prompt="USER:one"))
        second = pool.submit(gen.generate, _package("q2", user_prompt="USER:two"))
        r1 = first.result(timeout=10)
        r2 = second.result(timeout=10)

    assert r1.answer == "answer:USER:one"
    assert r1.prompt_tokens == 111
    assert r1.completion_tokens == 17
    assert r2.answer == "answer:USER:two"
    assert r2.prompt_tokens == 222
    assert r2.completion_tokens == 23
    # Shared fields reflect only whichever call wrote last; neither response
    # should have been built from them.
    assert {r1.prompt_tokens, r2.prompt_tokens} == {111, 222}


def test_real_providers_return_per_call_output_without_shared_state(monkeypatch):
    class _Resp:
        status_code = 200

        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    def fake_post(url, json=None, timeout=None, **kwargs):
        prompt = json["messages"][-1]["content"]
        if prompt == "first":
            return _Resp({
                "message": {"content": "answer one"},
                "prompt_eval_count": 10,
                "eval_count": 1,
            })
        return _Resp({
            "message": {"content": "answer two"},
            "prompt_eval_count": 20,
            "eval_count": 2,
        })

    monkeypatch.setattr(generator.httpx, "post", fake_post)
    provider = generator.OllamaProvider(
        base_url="http://localhost:11434", model="m"
    )

    first = provider.generate("first")
    second = provider.generate("second")

    assert isinstance(first, ProviderOutput)
    assert first.text == "answer one" == first
    assert (first.prompt_tokens, first.completion_tokens) == (10, 1)
    assert second.text == "answer two"
    assert (second.prompt_tokens, second.completion_tokens) == (20, 2)
    assert not hasattr(provider, "last_prompt_tokens")
    assert not hasattr(provider, "last_completion_tokens")


def test_generator_tolerates_plain_string_provider_output():
    class _PlainProvider:
        name = "ollama"
        model_name = "plain-model"

        def generate(self, prompt, **kwargs):
            return "plain answer"

    gen = Generator(provider="ollama")
    gen._providers["ollama"] = _PlainProvider()

    resp = gen.generate(_package("q"))

    assert resp.answer == "plain answer"
    assert resp.prompt_tokens is None
    assert resp.completion_tokens is None


# ── /query stage latency observability ────────────────────────────────────────

class _FakeStore:
    backend = "faiss"
    total_vectors = 3
    reranking_active = False

    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self._chunks = [_chunk()] if chunks is None else chunks

    def query(self, query_text, top_k, score_threshold, filter_by=None):
        return list(self._chunks)


class _TokenProvider:
    name = "ollama"
    model_name = "fake-token-model"

    def generate(self, prompt, **kwargs):
        return ProviderOutput(
            "mocked answer", prompt_tokens=13, completion_tokens=7
        )


def _client(monkeypatch, *, store=None, provider=None) -> TestClient:
    gen = Generator(provider="ollama")
    gen._providers["ollama"] = provider or _TokenProvider()
    monkeypatch.setattr(m, "_vector_store", store or _FakeStore(), raising=False)
    monkeypatch.setattr(m, "_generator", gen, raising=False)
    monkeypatch.setattr(m, "LLM_PROVIDER", "ollama", raising=False)
    return TestClient(m.app)


def test_query_returns_stage_timings_and_logs_structured_summary(
    monkeypatch, caplog
):
    monkeypatch.setattr(m, "CITATION_VERIFY_ENABLED", False, raising=False)
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="api.main")

    resp = client.post(
        "/query",
        json={"query": "who is rama"},
        headers={"X-Request-ID": "req-test-123"},
    )

    assert resp.status_code == 200
    body = resp.json()
    timings = body["timings_ms"]
    for key in (
        "normalize_ms",
        "retrieve_ms",
        "llm_ms",
        "verify_ms",
        "total_ms",
    ):
        assert key in timings
        assert isinstance(timings[key], (int, float))
        assert timings[key] >= 0.0
    assert timings["verify_ms"] == 0.0
    assert body["prompt_tokens"] == 13
    assert body["completion_tokens"] == 7

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "api.main" and "query_timing" in record.getMessage()
    ]
    assert len(lines) == 1
    line = lines[0]
    assert "\n" not in line
    for expected in (
        "request_id=req-test-123",
        "provider=ollama",
        "script=",
        "chunks=1",
        "prompt_tokens=13",
        "completion_tokens=7",
        "normalize_ms=",
        "retrieve_ms=",
        "llm_ms=",
        "verify_ms=",
        "total_ms=",
    ):
        assert expected in line


def test_query_no_result_branch_still_tracks_timings(monkeypatch, caplog):
    monkeypatch.setattr(m, "CITATION_VERIFY_ENABLED", True, raising=False)
    client = _client(monkeypatch, store=_FakeStore(chunks=[]))
    caplog.set_level(logging.INFO, logger="api.main")

    resp = client.post(
        "/query",
        json={"query": "who is rama"},
        headers={"X-Request-ID": "req-empty"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_chunks_retrieved"] == 0
    assert body["prompt_tokens"] == 13
    assert body["completion_tokens"] == 7
    timings = body["timings_ms"]
    assert timings["verify_ms"] == 0.0
    assert timings["llm_ms"] >= 0.0
    assert timings["total_ms"] >= 0.0

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "api.main" and "query_timing" in record.getMessage()
    ]
    assert len(lines) == 1
    assert "chunks=0" in lines[0]
    assert "request_id=req-empty" in lines[0]


def test_query_response_observability_fields_default_to_none():
    response = m.QueryResponse(
        answer="a",
        query="q",
        query_script="roman",
        model="m",
        provider="ollama",
        backend="ollama",
        sources_used=[],
        total_chunks_retrieved=0,
        score_threshold_used=0.1,
    )
    assert response.prompt_tokens is None
    assert response.completion_tokens is None
    assert response.timings_ms is None
