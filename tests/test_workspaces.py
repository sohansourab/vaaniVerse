"""Workspace isolation, document filtering, deletion, and request-scoped providers."""
from __future__ import annotations

import hashlib
import json
import os
import time

import faiss
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

import backend.main as api
import backend.workspaces as ws
from backend.workspaces import WorkspaceIndex
from core import security
from core.exceptions import LLMInferenceError
from ingestion.chunker import TextChunk
from ingestion.parser import parse_document
from reasoning.generator import GroqProvider, OllamaProvider, ProviderOutput
from retrieval.embeddings import EMBEDDING_DIM
from retrieval.hybrid import tokenize


def pdf(*pages: str) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def vector(text: str) -> np.ndarray:
    # A shared component keeps every passage above the relevance threshold,
    # while lexical components still distinguish documents.
    result = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    result[0] = 8.0
    for token in tokenize(text):
        digest = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "little")
        result[1 + digest % (EMBEDDING_DIM - 1)] += 1.0
    return result / np.linalg.norm(result)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("V2_QUERY_EXPANSION", "off")
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setattr(ws, "parse_document", lambda path, **kw: parse_document(path, ocr=False))
    monkeypatch.setattr(
        ws, "embed_chunks",
        lambda chunks, **kw: np.vstack([vector(c.text) for c in chunks]),
    )
    monkeypatch.setattr(ws, "embed_query", lambda text: vector(text))
    monkeypatch.setattr(ws.VectorStore, "_reranking_active", staticmethod(lambda: False))

    calls = []

    def fake_ollama(self, prompt, **kwargs):
        calls.append({"provider": "ollama", "model": self.model_name, "prompt": prompt, **kwargs})
        return ProviderOutput("This answer is supported by the document. [SOURCE 1]")

    def fake_groq(self, prompt, **kwargs):
        calls.append({
            "provider": "groq", "model": self.model_name,
            "prompt": prompt, "key": self._api_key, **kwargs,
        })
        return ProviderOutput("Cloud answer from the document. [SOURCE 1]")

    monkeypatch.setattr(OllamaProvider, "generate", fake_ollama)
    monkeypatch.setattr(GroqProvider, "generate", fake_groq)
    monkeypatch.setattr(
        api, "ollama_status",
        lambda: {"reachable": True, "models": ["qwen3.5:4b"], "default_model": "qwen3.5:4b"},
    )

    root = tmp_path / "workspaces"
    app = api.create_app(root)
    with TestClient(app) as client:
        yield {
            "client": client,
            "manager": app.state.workspaces,
            "root": root,
            "calls": calls,
        }


def workspace(client, name="Workspace"):
    response = client.post("/api/workspaces", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def upload(client, wid, *items, background=False):
    files = [("files", (name, content, "application/pdf")) for name, content in items]
    return client.post(
        f"/api/workspaces/{wid}/documents",
        files=files,
        params={"background": str(background).lower()},
    )


def ask(client, wid, question="What does this document describe?", **kwargs):
    return client.post(f"/api/workspaces/{wid}/ask", json={"question": question, **kwargs})


ALPHA = "The Alpha temple is built with carved granite pillars and a northern gateway."
BETA = "The Beta river has irrigation channels that supply water to the rice fields."
GAMMA = "The Gamma secret manuscript is about astronomy and the movement of the planets."


def test_workspace_creation_and_validation(env):
    client = env["client"]
    assert client.get("/api/workspaces").json() == {"workspaces": []}
    a = workspace(client, "  Reading room  ")
    b = workspace(client, "Research")
    listed = client.get("/api/workspaces").json()["workspaces"]
    assert [w["id"] for w in listed] == [a, b]
    assert listed[0]["name"] == "Reading room"
    assert client.post("/api/workspaces", json={"name": "   "}).status_code == 422
    assert client.get("/api/workspaces/not-a-workspace/documents").status_code == 404
    assert client.get(f"/api/workspaces/{'0' * 32}/documents").status_code == 404


def test_workspaces_are_isolated(env):
    client, manager, root = env["client"], env["manager"], env["root"]
    a, b = workspace(client, "A"), workspace(client, "B")
    shared = pdf(ALPHA)
    da = upload(client, a, ("book.pdf", shared)).json()["documents"][0]
    db, private = upload(
        client, b, ("book.pdf", shared), ("private.pdf", pdf(GAMMA))
    ).json()["documents"]

    assert da["id"] != db["id"]
    assert [d["id"] for d in client.get(f"/api/workspaces/{a}/documents").json()["documents"]] == [da["id"]]
    assert {d["id"] for d in client.get(f"/api/workspaces/{b}/documents").json()["documents"]} == {
        db["id"], private["id"]
    }

    response = ask(client, a, "What does the Gamma secret manuscript describe?")
    assert response.status_code == 200, response.text
    body = response.json()
    assert {s["doc_id"] for s in body["sources_used"]} == {da["id"]}
    assert GAMMA not in env["calls"][-1]["prompt"]
    assert "private.pdf" not in env["calls"][-1]["prompt"]

    assert ask(client, a, doc_ids=[private["id"]]).status_code == 404
    assert ask(client, a, doc_ids=[da["id"], private["id"]]).status_code == 404
    assert client.delete(f"/api/workspaces/{a}/documents/{private['id']}").status_code == 404

    job = upload(client, b, ("extra.pdf", pdf(BETA))).json()
    assert client.get(f"/api/workspaces/{a}/jobs/{job['id']}").status_code == 404

    for wid in (a, b):
        info = json.loads((root / wid / "workspace.json").read_text(encoding="utf-8"))
        snapshot = root / wid / "snapshots" / info["revision"]
        for name in ("index.faiss", "chunks.json", "bm25.json", "manifest.json"):
            assert (snapshot / name).is_file()
        records = manager._load(wid).index.catalog()
        assert records and all(r["workspace_id"] == wid for r in records)

    assert client.delete(f"/api/workspaces/{a}/documents/{da['id']}").status_code == 200
    assert len(client.get(f"/api/workspaces/{b}/documents").json()["documents"]) == 3
    stored = (root / b / "pdfs" / f"{private['id']}.pdf").read_bytes()
    assert hashlib.sha256(stored).hexdigest() == private["file_hash"]


def test_multi_pdf_upload_and_filtering(env):
    client = env["client"]
    wid = workspace(client)
    response = upload(
        client, wid,
        ("alpha.pdf", pdf(ALPHA)),
        ("beta.pdf", pdf(BETA, "Beta second page describes seasonal monsoon rainfall.")),
        ("gamma.pdf", pdf(GAMMA)),
    )
    assert response.status_code == 200, response.text
    docs = response.json()["documents"]
    assert len(docs) == 3
    assert docs[1]["total_pages"] == 2
    a, b, c = [d["id"] for d in docs]

    all_docs = ask(client, wid, top_k=20).json()
    assert {s["doc_id"] for s in all_docs["sources_used"]} == {a, b, c}

    one = ask(client, wid, "What is the Gamma secret manuscript?", doc_ids=[a]).json()
    assert {s["doc_id"] for s in one["sources_used"]} == {a}
    assert "Gamma secret manuscript describes" not in env["calls"][-1]["prompt"]

    two = ask(client, wid, doc_ids=[a, b], top_k=20).json()
    assert {s["doc_id"] for s in two["sources_used"]} == {a, b}
    assert two["hybrid"] is True

    assert ask(client, wid, doc_ids=[]).status_code == 400


def test_filter_precedes_candidate_limits(env, monkeypatch):
    client = env["client"]
    wid = workspace(client)
    # Many identical chunks outrank the selected document for this query.
    pages = [f"The Gamma astronomy section {i} is about the planets in the night sky." for i in range(65)]
    docs = upload(
        client, wid, ("many.pdf", pdf(*pages)), ("target.pdf", pdf(BETA))
    ).json()["documents"]
    result = ask(client, wid, "What is the Gamma astronomy of the planets?", doc_ids=[docs[1]["id"]], top_k=5)
    assert result.status_code == 200, result.text
    assert result.json()["sources_used"]
    assert {s["doc_id"] for s in result.json()["sources_used"]} == {docs[1]["id"]}


def test_deletion_removes_persisted_data(env):
    client, root = env["client"], env["root"]
    wid = workspace(client)
    original = pdf(ALPHA)
    a, b = upload(client, wid, ("alpha.pdf", original), ("beta.pdf", pdf(BETA))).json()["documents"]

    deleted = client.delete(f"/api/workspaces/{wid}/documents/{a['id']}")
    assert deleted.status_code == 200
    assert deleted.json()["removed_chunks"] == a["total_chunks"]
    assert not (root / wid / "pdfs" / f"{a['id']}.pdf").exists()

    restarted = ws.WorkspaceManager(root)
    state = restarted._load(wid)
    assert list(state.documents) == [b["id"]]
    assert all(r["doc_id"] == b["id"] for r in state.index.catalog())
    assert state.index._bm25_index().search("granite") == []
    assert state.index._bm25_index().search("irrigation")
    for path in (root / wid).rglob("*.json"):
        assert "carved granite" not in path.read_text(encoding="utf-8")

    assert {s["doc_id"] for s in ask(client, wid).json()["sources_used"]} == {b["id"]}
    assert client.delete(f"/api/workspaces/{wid}/documents/{a['id']}").status_code == 404
    assert ask(client, wid, doc_ids=[a["id"]]).status_code == 404

    assert client.delete(f"/api/workspaces/{wid}/documents/{b['id']}").status_code == 200
    empty = ws.WorkspaceManager(root)
    assert empty.list_documents(wid) == []
    assert empty._load(wid).index.total_vectors == 0
    assert empty._load(wid).index._bm25_index().size == 0
    assert ask(client, wid).status_code == 409

    restored = upload(client, wid, ("alpha.pdf", original))
    assert restored.status_code == 200
    assert len(restored.json()["documents"]) == 1


def test_duplicates_and_same_filename(env):
    client, root = env["client"], env["root"]
    wid = workspace(client)
    content = pdf(ALPHA)
    first = upload(client, wid, ("book.pdf", content), ("copy.pdf", content)).json()
    assert len(first["documents"]) == 1
    assert len(first["duplicates"]) == 1

    second = upload(client, wid, ("book.pdf", pdf(BETA))).json()
    assert len(second["documents"]) == 1
    docs = client.get(f"/api/workspaces/{wid}/documents").json()["documents"]
    assert len(docs) == 2
    assert len(list((root / wid / "pdfs").glob("*.pdf"))) == 2


@pytest.mark.parametrize(
    "filename,content,status",
    [
        ("notes.txt", b"hello", 422),
        ("../escape.pdf", b"%PDF-1.4", 400),
        ("..\\escape.pdf", b"%PDF-1.4", 400),
        ("fake.pdf", b"not a pdf", 422),
        ("corrupt.pdf", b"%PDF-1.4 broken", 422),
        ("empty.pdf", b"", 422),
    ],
)
def test_invalid_uploads_leave_no_files(env, filename, content, status):
    client, root = env["client"], env["root"]
    wid = workspace(client)
    response = upload(client, wid, (filename, content))
    assert response.status_code == status, response.text
    assert client.get(f"/api/workspaces/{wid}/documents").json()["documents"] == []
    assert list((root / wid / "pdfs").iterdir()) == []


def test_upload_limits_and_partial_failure(env, monkeypatch):
    client, root = env["client"], env["root"]
    wid = workspace(client)
    response = upload(client, wid, ("good.pdf", pdf(ALPHA)), ("blank.pdf", pdf("")))
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "completed_with_errors"
    assert len(response.json()["documents"]) == 1
    assert response.json()["errors"][0]["filename"] == "blank.pdf"

    monkeypatch.setattr(ws, "MAX_PDF_PAGES", 1)
    assert upload(client, wid, ("long.pdf", pdf(BETA, GAMMA))).status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0)
    assert upload(client, wid, ("large.pdf", pdf(BETA))).status_code == 413
    assert len(list((root / wid / "pdfs").iterdir())) == 1


def test_background_indexing_progress(env):
    client = env["client"]
    wid = workspace(client)
    response = upload(client, wid, ("a.pdf", pdf(ALPHA)), ("b.pdf", pdf(BETA)), background=True)
    assert response.status_code == 202
    job_id = response.json()["id"]
    deadline = time.time() + 20
    while time.time() < deadline:
        job = client.get(f"/api/workspaces/{wid}/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    assert job["progress"] == 100
    assert job["completed_files"] == 2
    assert len(client.get(f"/api/workspaces/{wid}/documents").json()["documents"]) == 2


def test_failed_commit_preserves_previous_state(env, monkeypatch):
    client, manager, root = env["client"], env["manager"], env["root"]
    wid = workspace(client)
    doc = upload(client, wid, ("a.pdf", pdf(ALPHA))).json()["documents"][0]

    original = ws.write_json

    def fail(path, data):
        if path.name == "workspace.json":
            raise OSError("disk failure")
        return original(path, data)

    monkeypatch.setattr(ws, "write_json", fail)
    with pytest.raises(OSError):
        manager.delete_document(wid, doc["id"])
    monkeypatch.setattr(ws, "write_json", original)
    assert [d["id"] for d in ws.WorkspaceManager(root).list_documents(wid)] == [doc["id"]]
    assert (root / wid / "pdfs" / f"{doc['id']}.pdf").exists()


def test_providers_and_key_privacy(env, monkeypatch, caplog):
    client, root = env["client"], env["root"]
    wid = workspace(client)
    upload(client, wid, ("a.pdf", pdf(ALPHA)))
    secret = "gsk_test_private_request_key_123456"
    before = dict(os.environ)

    local = ask(client, wid, model="gemma2:9b", groq_api_key=secret)
    assert local.status_code == 200, local.text
    assert local.json()["provider"] == "ollama"
    assert local.json()["model"] == "gemma2:9b"

    direct = ask(client, wid, provider="groq", groq_api_key=secret)
    assert direct.status_code == 200
    assert direct.json()["provider"] == "groq"
    assert ask(client, wid, provider="groq").status_code == 400

    def unavailable(self, prompt, **kwargs):
        raise LLMInferenceError("offline")

    monkeypatch.setattr(OllamaProvider, "generate", unavailable)
    assert ask(client, wid).status_code == 502
    fallback = ask(client, wid, model="gemma2:9b", groq_api_key=secret)
    assert fallback.status_code == 200
    assert fallback.json()["provider"] == "groq"
    assert fallback.json()["model"] == api.GROQ_MODEL

    invalid = client.post(
        f"/api/workspaces/{wid}/ask",
        json={"question": "", "groq_api_key": secret},
    )
    assert invalid.status_code == 422
    assert secret not in invalid.text
    invalid_type = client.post(
        f"/api/workspaces/{wid}/ask",
        json={"question": "hello", "groq_api_key": [secret]},
    )
    assert invalid_type.status_code == 422
    assert secret not in invalid_type.text

    def leaking(self, prompt, **kwargs):
        return ProviderOutput(f"Unexpected output {secret}")

    monkeypatch.setattr(GroqProvider, "generate", leaking)
    redacted = ask(client, wid, provider="groq", groq_api_key=secret)
    assert secret not in redacted.text

    assert dict(os.environ) == before
    assert secret not in caplog.text
    for path in root.rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()


def test_no_relevant_results_and_auth(env, monkeypatch):
    client = env["client"]
    wid = workspace(client)
    upload(client, wid, ("a.pdf", pdf(ALPHA)))
    response = ask(client, wid, score_threshold=1.0)
    assert response.status_code == 200
    assert response.json()["sources_used"] == []
    assert env["calls"] == []

    assert client.get(
        "/api/workspaces", headers={"Origin": "https://example.com"}
    ).status_code == 403

    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "server-test-key")
    assert client.get("/api/workspaces").status_code == 401
    assert client.get(
        "/api/workspaces", headers={"X-API-Key": "server-test-key"}
    ).status_code == 200


def _unit_rows(n: int, dim: int = EMBEDDING_DIM, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((n, dim), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _filled_index(directory, n: int = 40, docs: int = 4) -> WorkspaceIndex:
    index = WorkspaceIndex(directory)
    vectors = _unit_rows(n)
    chunks = [
        TextChunk(
            chunk_id=f"c{i}",
            text=f"passage {i} about document {i % docs}",
            token_len=6,
            metadata={
                "page_number": i + 1,
                "doc_id": f"doc{i % docs}",
                "workspace_id": "w" * 32,
            },
        )
        for i in range(n)
    ]
    index._store.add(chunks, vectors)
    return index


def _reconstruct_all(index: WorkspaceIndex) -> np.ndarray:
    ntotal = index._store._index.ntotal
    if ntotal == 0:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    return np.ascontiguousarray(
        index._store._index.reconstruct_n(0, ntotal), dtype=np.float32
    )


def _legacy_select(index: WorkspaceIndex, predicate) -> tuple[np.ndarray, list[dict]]:
    records = index._store.catalog()
    keep = [i for i, record in enumerate(records) if predicate(record)]
    if not keep:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32), []
    vectors = index._store._index.reconstruct_n(0, index._store._index.ntotal)
    return (
        np.ascontiguousarray(vectors[keep], dtype=np.float32),
        [dict(records[i]) for i in keep],
    )


def _search_ids_scores(index: WorkspaceIndex, query: np.ndarray, k: int = 8):
    query = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
    scores, ids = index._store._index.search(query, min(k, index._store._index.ntotal))
    return ids[0].tolist(), scores[0].tolist()


def test_select_all_reuses_index_and_matches_legacy_search(tmp_path):
    index = _filled_index(tmp_path, n=48)
    selected = index.select(lambda _: True)
    assert selected is index
    legacy_vectors, legacy_meta = _legacy_select(index, lambda _: True)
    np.testing.assert_array_equal(_reconstruct_all(selected), legacy_vectors)
    assert [r["chunk_id"] for r in selected.catalog()] == [r["chunk_id"] for r in legacy_meta]
    query = _unit_rows(1, seed=99)[0]
    assert _search_ids_scores(selected, query) == _search_ids_scores(index, query)


def test_select_subset_matches_legacy_reconstruct_path(tmp_path):
    index = _filled_index(tmp_path, n=50, docs=5)
    predicate = lambda record: record["doc_id"] in {"doc0", "doc2"}
    selected = index.select(predicate)
    assert selected is not index
    legacy_vectors, legacy_meta = _legacy_select(index, predicate)
    np.testing.assert_array_equal(_reconstruct_all(selected), legacy_vectors)
    assert selected.catalog() == legacy_meta
    query = _unit_rows(1, seed=123)[0]
    selected_ids, selected_scores = _search_ids_scores(selected, query)
    legacy = faiss.IndexFlatIP(EMBEDDING_DIM)
    legacy.add(legacy_vectors)
    scores, ids = legacy.search(
        np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32),
        min(8, legacy.ntotal),
    )
    assert selected_ids == ids[0].tolist()
    np.testing.assert_allclose(selected_scores, scores[0], rtol=0, atol=0)
    kept_docs = {record["doc_id"] for record in selected.catalog()}
    assert kept_docs == {"doc0", "doc2"}


def test_select_empty_returns_empty_index(tmp_path):
    index = _filled_index(tmp_path, n=12)
    selected = index.select(lambda _: False)
    assert selected is not index
    assert selected.total_vectors == 0
    assert selected.catalog() == []
    assert index.total_vectors == 12


def test_clone_is_independent_of_original(tmp_path):
    index = _filled_index(tmp_path, n=16)
    cloned = index.clone()
    assert cloned is not index
    np.testing.assert_array_equal(_reconstruct_all(cloned), _reconstruct_all(index))
    assert cloned.catalog() == [dict(r) for r in index.catalog()]

    extra = TextChunk(
        chunk_id="extra",
        text="cloned write",
        token_len=2,
        metadata={"page_number": 99, "doc_id": "doc-new", "workspace_id": "w" * 32},
    )
    cloned._store.add([extra], _unit_rows(1, seed=3))
    cloned.catalog()[0]["text"] = "mutated clone metadata"
    assert index.total_vectors == 16
    assert cloned.total_vectors == 17
    assert index.catalog()[0]["text"] != "mutated clone metadata"
    query = _unit_rows(1, seed=5)[0]
    assert _search_ids_scores(index, query)[0] != _search_ids_scores(cloned, query)[0] or (
        index.total_vectors != cloned.total_vectors
    )
