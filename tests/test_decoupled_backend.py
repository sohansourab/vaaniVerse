import json

import httpx
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend import main
from core import config, security
from retrieval import embeddings


def _vector(text):
    vector = np.zeros(embeddings.EMBEDDING_DIM, dtype=np.float32)
    vector[0] = 1.0
    vector[1] = 0.1
    return vector.tolist()


@pytest.fixture
def provider_calls(monkeypatch):
    calls = []
    monkeypatch.setenv("EMBEDDING_PROVIDER", "cloudflare")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-test-token")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-token")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBED_BATCH_SIZE", raising=False)
    monkeypatch.setattr(embeddings.time, "sleep", lambda _: None)

    def post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        request = httpx.Request("POST", url)
        if "cloudflare.com" in url:
            texts = json.get("documents") or json.get("queries") or json.get("text")
            return httpx.Response(
                200, request=request,
                json={"success": True, "result": {"data": [_vector(t) for t in texts]}},
            )
        return httpx.Response(
            200, request=request,
            json={"embeddings": [
                {"values": _vector(item["content"]["parts"][0]["text"])}
                for item in json["requests"]
            ]},
        )

    monkeypatch.setattr(embeddings.httpx, "post", post)
    return calls


def _pdf(text="Awareness is the nature of the self. The mind observes many thoughts."):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def client(tmp_path, monkeypatch, provider_calls):
    monkeypatch.setenv("VAANIVERSE_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SEED_SAMPLE_INDEX", "false")
    monkeypatch.setattr(main, "_store", None)
    monkeypatch.setattr(main, "_seed_pending", False)
    monkeypatch.setattr(security, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setattr(config, "GROQ_API_KEY", "server-test-key")
    with TestClient(main.app) as test_client:
        yield test_client


def test_cloudflare_batches_and_normalizes(provider_calls):
    vectors = embeddings.embed_texts(
        [f"text {i}" for i in range(35)], batch_size=40, show_progress=False
    )
    assert vectors.shape == (35, 1024)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
    assert [len(call["json"]["documents"]) for call in provider_calls] == [32, 3]

    query = embeddings.embed_query("నేను ఎవరు?")
    assert query.shape == (1024,)
    assert provider_calls[-1]["json"] == {"queries": ["నేను ఎవరు?"]}


def test_gemini_documents_and_queries(provider_calls, monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    embeddings.embed_texts(["document"], show_progress=False)
    embeddings.embed_query("question")
    first, second = [call["json"]["requests"][0] for call in provider_calls]
    assert first["taskType"] == "RETRIEVAL_DOCUMENT"
    assert second["taskType"] == "RETRIEVAL_QUERY"
    assert first["outputDimensionality"] == 1024
    assert "gemini-test-token" not in provider_calls[0]["url"]


def test_embedding_errors_are_reported(provider_calls, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "")
    monkeypatch.delenv("CLOUDFLARE_AUTH_TOKEN", raising=False)
    with pytest.raises(embeddings.EmbeddingError, match="CLOUDFLARE_API_TOKEN"):
        embeddings.embed_texts(["text"], show_progress=False)

    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-test-token")
    monkeypatch.setattr(
        embeddings.httpx, "post",
        lambda *a, **k: httpx.Response(401, json={"error": "unauthorized"}),
    )
    with pytest.raises(embeddings.EmbeddingError, match="HTTP 401"):
        embeddings.embed_texts(["text"], show_progress=False)


def test_ingest_ask_and_byok(client, monkeypatch, caplog):
    used = []

    class FakeGroq:
        def __init__(self, api_key):
            used.append(api_key)
            self.api_key = api_key
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            from types import SimpleNamespace
            if self.api_key == "bad-user-key":
                raise RuntimeError(f"Invalid key {self.api_key}")
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="Awareness is the nature of the self. [SOURCE 1]"),
                    finish_reason="stop",
                )],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        def close(self):
            pass

    from reasoning import generator
    monkeypatch.setattr(generator, "Groq", FakeGroq)

    assert client.get("/api/health").json()["status"] == "ok"
    assert client.post("/api/ask", json={"question": "What is awareness?"}).status_code == 409

    pdf = _pdf()
    response = client.post(
        "/api/ingest",
        files={"file": ("book.pdf", pdf, "application/pdf")},
        headers={"X-Upload-ID": "upload-test-1"},
    )
    assert response.status_code == 200, response.text
    assert response.json() == {
        "status": "success", "source": "book.pdf", "chunks_count": 1, "pages": 1,
    }
    assert client.get("/api/ingest/progress/upload-test-1").json()["stage"] == "done"

    duplicate = client.post("/api/ingest", files={"file": ("book.pdf", pdf, "application/pdf")})
    assert duplicate.json()["status"] == "skipped_unchanged"

    for body, headers in [
        ({"question": "What is awareness?"}, {}),
        ({"question": "What is awareness?", "groq_api_key": "body-user-key"}, {}),
        ({"question": "What is awareness?"}, {"X-Groq-API-Key": "header-user-key"}),
        ({"question": "What is awareness?"}, {}),
    ]:
        answer = client.post("/api/ask", json=body, headers=headers)
        assert answer.status_code == 200, answer.text
        data = answer.json()
        assert data["citations"][0]["source"] == "book.pdf"
        assert data["metadata"]["hybrid"] is True

    assert used == ["server-test-key", "body-user-key", "header-user-key", "server-test-key"]

    failed = client.post(
        "/api/ask",
        json={"question": "What is awareness?", "groq_api_key": "bad-user-key"},
    )
    assert failed.status_code == 502
    assert "bad-user-key" not in failed.text
    assert "bad-user-key" not in caplog.text
    assert used[-1] == "bad-user-key"

    invalid = client.post(
        "/api/ask",
        json={"question": "", "groq_api_key": {"secret": "leaky-key"}},
    )
    assert invalid.status_code == 422
    assert "leaky-key" not in invalid.text


def test_failed_replacement_preserves_index(client, monkeypatch):
    first = client.post("/api/ingest", files={"file": ("book.pdf", _pdf(), "application/pdf")})
    assert first.status_code == 200

    def fail(*args, **kwargs):
        raise embeddings.EmbeddingError("Embedding service unavailable.")

    monkeypatch.setattr(embeddings, "embed_chunks", fail)
    response = client.post(
        "/api/ingest",
        files={"file": ("book.pdf", _pdf("Completely different replacement document content."), "application/pdf")},
    )
    assert response.status_code == 502
    assert client.get("/api/health").json()["total_vectors"] == 1
    assert "Awareness" in main._store.catalog()[0]["text"]


def test_rejects_invalid_uploads(client):
    assert client.post(
        "/api/ingest", files={"file": ("notes.txt", b"hello", "text/plain")}
    ).status_code == 422
    assert client.post(
        "/api/ingest", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}
    ).status_code == 422
    assert client.post(
        "/api/ingest", files={"file": ("empty.pdf", b"", "application/pdf")}
    ).status_code == 422


def test_sample_corpus_is_reembedded(client, monkeypatch, tmp_path):
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "vaaniverse_meta.json").write_text(json.dumps([
        {"chunk_id": "sample_1", "text": "Sample passage about awareness.",
         "source": "sample.pdf", "page_number": 1, "script": "roman"},
    ]), encoding="utf-8")
    monkeypatch.setattr(config, "INDEX_DIR", seed_dir)
    monkeypatch.setenv("SEED_SAMPLE_INDEX", "true")
    monkeypatch.setattr(main, "_store", None)

    health = client.get("/api/health").json()
    assert health["sources"] == ["sample.pdf"]
    assert health["sample_index_pending"] is True

    response = client.post("/api/ingest", files={"file": ("book.pdf", _pdf(), "application/pdf")})
    assert response.status_code == 200, response.text
    assert client.get("/api/health").json()["sources"] == ["book.pdf", "sample.pdf"]

    # A restart loads the persisted provider-specific index.
    monkeypatch.setattr(main, "_store", None)
    assert client.get("/api/health").json()["total_vectors"] == 2


def test_cors(client):
    response = client.options(
        "/api/ask",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-groq-api-key",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
