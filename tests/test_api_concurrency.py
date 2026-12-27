"""API regression tests for non-blocking routes, locking and error mapping.

All external work is faked; the tests exercise the FastAPI endpoints directly
through TestClient / httpx's ASGI transport without loading models or a real
vector index.
"""
from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import api.main as m
from core import security
from core.exceptions import IndexNotFoundError, LLMInferenceError, VectorStoreError
from ingestion.chunker import TextChunk
from ingestion.parser import ParsedDocument


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(security, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setattr(m, "DATA_DIR", tmp_path)
    # Each test gets a fresh lock so a contended lock never stays bound to a
    # previous test's event loop.
    monkeypatch.setattr(m, "_store_lock", asyncio.Lock(), raising=False)


def _parsed(pages: int = 1) -> ParsedDocument:
    return ParsedDocument(
        source_path  = "x.pdf",
        total_pages  = pages,
        pages        = [],
        doc_metadata = {"source": "x.pdf"},
    )


def _chunks() -> list[TextChunk]:
    return [TextChunk(
        chunk_id = "x.pdf_p1_0",
        text     = "hello",
        token_len = 1,
        metadata = {"source": "x.pdf", "page_number": 1, "script": "roman"},
    )]


# ── error handling fixes ──────────────────────────────────────────────────────

class _EmptyStore:
    backend = "faiss"
    total_vectors = 5
    reranking_active = False

    def query(self, **kwargs):
        return []


class _FailingGenerator:
    default_provider = "ollama"

    def generate(self, package, provider=None):
        raise LLMInferenceError("provider unavailable")


def test_no_result_llm_failure_returns_502(monkeypatch):
    monkeypatch.setattr(m, "_vector_store", _EmptyStore(), raising=False)
    monkeypatch.setattr(m, "_generator", _FailingGenerator(), raising=False)
    monkeypatch.setattr(m, "LLM_PROVIDER", "ollama", raising=False)

    resp = TestClient(m.app).post("/query", json={"query": "who is rama"})

    assert resp.status_code == 502
    assert resp.json()["detail"] == "provider unavailable"


class _IndexMissingStore:
    backend = "faiss"
    total_vectors = 5
    reranking_active = False

    def query(self, **kwargs):
        raise IndexNotFoundError("no index on disk")


def test_search_index_not_found_returns_503(monkeypatch):
    monkeypatch.setattr(m, "_vector_store", _IndexMissingStore(), raising=False)

    resp = TestClient(m.app).get("/search", params={"q": "who is rama"})

    assert resp.status_code == 503
    assert resp.json()["detail"] == "no index on disk"


class _FailingResetStore:
    def __init__(self):
        pass

    def reset(self):
        raise VectorStoreError("disk full")


def test_reset_vector_store_error_returns_handled_500(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(m, "VectorStore", _FailingResetStore)
    monkeypatch.setattr(m, "_vector_store", sentinel, raising=False)

    resp = TestClient(m.app).delete("/index/reset")

    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "reset failed" in detail.lower()
    assert "disk full" in detail
    # A failed reset must not swap out the working store.
    assert m._vector_store is sentinel


# ── concurrent ingest serialization ───────────────────────────────────────────

class _RecordingStore:
    backend = "faiss"
    reranking_active = False

    def __init__(self):
        self.events: list[tuple[str, str]] = []
        self._guard = threading.Lock()
        self._total = 0

    def _record(self, kind: str, source: str) -> None:
        with self._guard:
            self.events.append((kind, source))

    def remove_source(self, source, persist=True):
        self._record("remove", source)
        time.sleep(0.05)
        return 0

    def index_chunks(self, chunks, show_progress=True, persist=True):
        source = chunks[0].metadata["source"]
        self._record("index", source)
        time.sleep(0.05)
        with self._guard:
            self._total += len(chunks)

    def sources(self):
        with self._guard:
            return sorted({source for kind, source in self.events if kind == "index"})

    @property
    def total_vectors(self):
        with self._guard:
            return self._total


def test_concurrent_ingests_do_not_interleave_store_mutations(monkeypatch):
    store = _RecordingStore()
    parse_barrier = threading.Barrier(2, timeout=5)

    def fake_parse(path, extract_images=True):
        # Both parses must be in flight together; this also proves parsing is
        # offloaded to worker threads rather than blocking the event loop.
        parse_barrier.wait()
        return _parsed()

    monkeypatch.setattr(m, "_vector_store", store, raising=False)
    monkeypatch.setattr(m, "parse_document", fake_parse)
    monkeypatch.setattr(m, "chunk_document", lambda doc: _chunks())

    async def run():
        transport = httpx.ASGITransport(app=m.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await asyncio.gather(
                client.post(
                    "/ingest",
                    files={"file": ("a.pdf", b"%PDF-1.4 a", "application/pdf")},
                ),
                client.post(
                    "/ingest",
                    files={"file": ("b.pdf", b"%PDF-1.4 b", "application/pdf")},
                ),
            )

    first, second = asyncio.run(run())

    assert first.status_code == 200
    assert second.status_code == 200
    assert store.events in (
        [("remove", "a.pdf"), ("index", "a.pdf"),
         ("remove", "b.pdf"), ("index", "b.pdf")],
        [("remove", "b.pdf"), ("index", "b.pdf"),
         ("remove", "a.pdf"), ("index", "a.pdf")],
    )
