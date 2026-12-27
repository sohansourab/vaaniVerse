"""Step 3 hardening tests: upload confinement/streaming, CORS, proxy trust."""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.requests import Request

import api.main as m
from core import security
from core.exceptions import VectorStoreError
from ingestion.chunker import TextChunk
from ingestion.parser import ParsedDocument


# ── fixtures / helpers ────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(security, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setattr(m, "DATA_DIR", tmp_path)
    monkeypatch.setattr(m, "_store_lock", asyncio.Lock(), raising=False)


class _Store:
    backend = "faiss"
    reranking_active = False

    def __init__(self, *, fail_index: bool = False):
        self._total = 5
        self._fail_index = fail_index
        self.indexed = None

    def remove_source(self, source, persist=True):
        return 0

    def index_chunks(self, chunks, show_progress=True, persist=True):
        if self._fail_index:
            raise VectorStoreError("index write failed")
        self.indexed = chunks
        self._total += len(chunks)

    def sources(self):
        return ["x.pdf"]

    @property
    def total_vectors(self):
        return self._total


def _parsed() -> ParsedDocument:
    return ParsedDocument(
        source_path="x.pdf",
        total_pages=1,
        pages=[],
        doc_metadata={"source": "x.pdf"},
    )


def _chunks() -> list[TextChunk]:
    return [TextChunk(
        chunk_id="x.pdf_p1_0",
        text="hello",
        token_len=1,
        metadata={"source": "x.pdf", "page_number": 1, "script": "roman"},
    )]


def _client(monkeypatch, store: _Store | None = None) -> TestClient:
    monkeypatch.setattr(m, "_vector_store", store or _Store(), raising=False)
    monkeypatch.setattr(m, "parse_document", lambda *a, **k: _parsed())
    monkeypatch.setattr(m, "chunk_document", lambda *a, **k: _chunks())
    return TestClient(m.app)


def _pdf(name: str, content: bytes = b"%PDF-1.4 hello"):
    return {"file": (name, content, "application/pdf")}


# ── upload filename confinement ───────────────────────────────────────────────

@pytest.mark.parametrize(
    "bad_name",
    ["../../evil.pdf", "/etc/passwd.pdf", "..\\..\\evil.pdf", "sub/evil.pdf", ".", ".."],
)
def test_ingest_rejects_traversal_filenames(monkeypatch, tmp_path, bad_name):
    client = _client(monkeypatch)
    resp = client.post("/ingest", files=_pdf(bad_name))

    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_sanitize_upload_filename_rejects_empty_and_path_forms():
    for bad in ("", "   ", ".", "..", "../x.pdf", "/etc/passwd.pdf", "a\\b.pdf"):
        with pytest.raises(HTTPException) as exc:
            m._sanitize_upload_filename(bad)
        assert exc.value.status_code == 400


# ── upload streaming / cleanup ────────────────────────────────────────────────

def test_oversized_upload_returns_413_and_leaves_no_partial_file(monkeypatch, tmp_path):
    client = _client(monkeypatch)
    monkeypatch.setattr(m, "MAX_UPLOAD_MB", 1)
    content = b"%PDF-1.4\n" + b"x" * (1024 * 1024)

    resp = client.post("/ingest", files=_pdf("big.pdf", content))

    assert resp.status_code == 413
    assert list(tmp_path.iterdir()) == []


class _ChunkedUpload:
    """Minimal UploadFile double with no declared size and multi-chunk reads."""
    filename = "partial.pdf"
    size = None

    def __init__(self, chunks: list[bytes]):
        self._chunks = iter(chunks)
        self.read_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        await asyncio.sleep(0)
        self.read_sizes.append(size)
        return next(self._chunks, b"")


def test_streamed_oversized_upload_aborts_and_removes_partial_file(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "_vector_store", _Store(), raising=False)
    monkeypatch.setattr(m, "MAX_UPLOAD_MB", 1)  # 1 MiB limit
    monkeypatch.setattr(m, "_UPLOAD_CHUNK_SIZE", 600 * 1024)
    upload = _ChunkedUpload([
        b"%PDF-1.4\n" + b"a" * (600 * 1024),
        b"b" * (500 * 1024),
    ])

    with pytest.raises(HTTPException) as exc:
        asyncio.run(m.ingest_document(upload))

    assert exc.value.status_code == 413
    assert upload.read_sizes
    assert list(tmp_path.iterdir()) == []


def test_parse_failure_removes_uploaded_file(monkeypatch, tmp_path):
    client = _client(monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("corrupt pdf")

    monkeypatch.setattr(m, "parse_document", _boom)

    resp = client.post("/ingest", files=_pdf("parse-fail.pdf"))

    assert resp.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_index_failure_removes_uploaded_file(monkeypatch, tmp_path):
    client = _client(monkeypatch, store=_Store(fail_index=True))

    resp = client.post("/ingest", files=_pdf("index-fail.pdf"))

    assert resp.status_code == 500
    assert "Indexing failed" in resp.json()["detail"]
    assert list(tmp_path.iterdir()) == []


# ── proxy header trust ────────────────────────────────────────────────────────

def _request_with_peer(peer: str, forwarded_for: str | None = None) -> Request:
    headers = []
    if forwarded_for is not None:
        headers.append((b"x-forwarded-for", forwarded_for.encode("latin-1")))
    return Request({
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": headers,
        "client": (peer, 50000),
        "server": ("testserver", 80),
    })


def test_client_key_ignores_spoofed_xff_when_trusted_proxies_unset(monkeypatch):
    monkeypatch.setattr(security, "TRUSTED_PROXIES", "")
    monkeypatch.delenv("TRUSTED_PROXIES", raising=False)

    request = _request_with_peer("203.0.113.7", "1.2.3.4, 5.6.7.8")

    assert security._client_key(request) == "203.0.113.7"


def test_client_key_honors_xff_from_trusted_cidr(monkeypatch):
    monkeypatch.setattr(security, "TRUSTED_PROXIES", "10.0.0.0/8")

    request = _request_with_peer("10.1.2.3", "198.51.100.9, 10.1.2.3")

    assert security._client_key(request) == "198.51.100.9"


def test_client_key_ignores_xff_from_untrusted_peer(monkeypatch):
    monkeypatch.setattr(security, "TRUSTED_PROXIES", "10.0.0.0/8")

    request = _request_with_peer("192.0.2.10", "198.51.100.9")

    assert security._client_key(request) == "192.0.2.10"


def test_client_key_reads_trusted_proxies_from_environment(monkeypatch):
    monkeypatch.setattr(security, "TRUSTED_PROXIES", security._TRUSTED_PROXIES_DEFAULT)
    monkeypatch.setenv("TRUSTED_PROXIES", "10.0.0.0/8")

    request = _request_with_peer("10.9.8.7", "198.51.100.9")

    assert security._client_key(request) == "198.51.100.9"


# ── CORS hardening ────────────────────────────────────────────────────────────

def test_cors_default_is_local_streamlit_origins():
    origins, credentials = m._cors_settings(None)
    assert origins == ["http://localhost:8501", "http://127.0.0.1:8501"]
    assert credentials is True


def test_cors_wildcard_disables_credentials():
    origins, credentials = m._cors_settings("*")
    assert origins == ["*"]
    assert credentials is False

    origins, credentials = m._cors_settings("http://localhost:8501, *")
    assert "*" in origins
    assert credentials is False


def test_app_cors_middleware_never_uses_wildcard_with_credentials():
    middleware = [
        mw for mw in m.app.user_middleware
        if getattr(mw, "cls", None) is CORSMiddleware
    ]
    assert middleware
    kwargs = middleware[0].kwargs
    assert not ("*" in kwargs.get("allow_origins", []) and kwargs.get("allow_credentials"))
