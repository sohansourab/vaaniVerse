"""Step 7 practical-ingestion tests: hash skip, PDF errors, per-page OCR, batching.

Everything here is offline: OCR engines and the embedding model are fakes, and
PDFs are generated in memory / tmp_path with PyMuPDF.
"""
from __future__ import annotations

import asyncio
import hashlib

import numpy as np
import pymupdf as fitz  # PyMuPDF (the `fitz` name is a deprecated alias)
import pytest
from fastapi.testclient import TestClient

import api.main as m
from core import security
from core.exceptions import DocumentParseError
from ingestion import parser
from ingestion.chunker import TextChunk
from ingestion.ocr import OCRResult
from retrieval import embeddings


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(security, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setattr(m, "DATA_DIR", tmp_path)
    monkeypatch.setattr(m, "_store_lock", asyncio.Lock(), raising=False)


class _FakeStore:
    backend = "faiss"
    reranking_active = False

    def __init__(self, records: list[dict] | None = None, total: int | None = None):
        self._records = list(records or [])
        self._total = len(self._records) if total is None else total
        self.remove_calls = 0
        self.index_calls = 0
        self.indexed_chunks: list[list] = []

    def catalog(self):
        return list(self._records)

    def remove_source(self, source, persist=True):
        self.remove_calls += 1
        return 0

    def index_chunks(self, chunks, show_progress=True, persist=True):
        self.index_calls += 1
        self._total += len(chunks)
        self.indexed_chunks.append(list(chunks))

    def sources(self):
        return sorted({r.get("source", "unknown") for r in self._records})

    @property
    def total_vectors(self):
        return self._total


def _upload(name: str, content: bytes):
    return {"file": (name, content, "application/pdf")}


def _make_encrypted_pdf(path) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "This page is encrypted and needs a password.")
    doc.save(
        str(path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    doc.close()
    return path.read_bytes()


# ── hash-based skip ────────────────────────────────────────────────────────────

def test_reuploading_same_pdf_skips_parse_and_index(monkeypatch, tmp_path):
    content = b"%PDF-1.4\nidentical bytes"
    file_hash = hashlib.sha256(content).hexdigest()
    records = [
        {
            "chunk_id": f"same.pdf_p1_{i}",
            "text": f"chunk {i}",
            "source": "same.pdf",
            "file_hash": file_hash,
            "pipeline_version": parser.PIPELINE_VERSION,
            "page_number": 1,
            "total_pages": 3,
        }
        for i in range(3)
    ]
    store = _FakeStore(records=records)
    monkeypatch.setattr(m, "_vector_store", store, raising=False)

    def _fail(*_a, **_k):
        raise AssertionError("unchanged upload must not parse/chunk/index")

    monkeypatch.setattr(m, "parse_document", _fail)
    monkeypatch.setattr(m, "chunk_document", _fail)

    resp = TestClient(m.app).post("/ingest", files=_upload("same.pdf", content))

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "skipped_unchanged"
    assert body["source"] == "same.pdf"
    assert body["file_hash"] == file_hash
    assert body["total_chunks"] == 3
    assert body["total_pages"] == 3
    assert body["replaced"] is False
    assert body["replaced_chunks"] == 0
    assert store.remove_calls == 0
    assert store.index_calls == 0


def test_same_name_with_changed_bytes_is_reingested(monkeypatch):
    content = b"%PDF-1.4\nnew content"
    old_hash = hashlib.sha256(b"old bytes").hexdigest()
    store = _FakeStore(records=[{
        "chunk_id": "same.pdf_p1_0",
        "text": "old",
        "source": "same.pdf",
        "file_hash": old_hash,
        "total_pages": 1,
    }])
    monkeypatch.setattr(m, "_vector_store", store, raising=False)
    parsed = parser.ParsedDocument(
        source_path="same.pdf", total_pages=1, pages=[],
        doc_metadata={"source": "same.pdf"},
    )
    monkeypatch.setattr(m, "parse_document", lambda *a, **k: parsed)
    monkeypatch.setattr(m, "chunk_document", lambda *a, **k: [TextChunk(
        chunk_id="same.pdf_p1_0",
        text="new",
        token_len=1,
        metadata={"source": "same.pdf", "page_number": 1, "total_pages": 1},
    )])

    resp = TestClient(m.app).post("/ingest", files=_upload("same.pdf", content))

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert store.index_calls == 1


def test_same_bytes_with_stale_pipeline_version_is_reingested(monkeypatch):
    content = b"%PDF-1.4\nidentical bytes"
    file_hash = hashlib.sha256(content).hexdigest()
    store = _FakeStore(records=[{
        "chunk_id": "same.pdf_p1_0",
        "text": "legacy mojibake",
        "source": "same.pdf",
        "file_hash": file_hash,
        "pipeline_version": "old-pipeline",
        "total_pages": 1,
    }])
    monkeypatch.setattr(m, "_vector_store", store, raising=False)
    parsed = parser.ParsedDocument(
        source_path="same.pdf", total_pages=1, pages=[],
        doc_metadata={"source": "same.pdf"},
    )
    monkeypatch.setattr(m, "parse_document", lambda *a, **k: parsed)
    monkeypatch.setattr(m, "chunk_document", lambda *a, **k: [TextChunk(
        chunk_id="same.pdf_p1_0",
        text="clean text",
        token_len=1,
        metadata={"source": "same.pdf", "page_number": 1, "total_pages": 1},
    )])

    resp = TestClient(m.app).post("/ingest", files=_upload("same.pdf", content))

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert store.index_calls == 1
    assert store.indexed_chunks[0][0].metadata["pipeline_version"] == parser.PIPELINE_VERSION
    assert store.indexed_chunks[0][0].metadata["file_hash"] == file_hash


def test_same_bytes_without_pipeline_version_is_reingested(monkeypatch):
    content = b"%PDF-1.4\nidentical bytes"
    file_hash = hashlib.sha256(content).hexdigest()
    store = _FakeStore(records=[{
        "chunk_id": "same.pdf_p1_0",
        "text": "legacy mojibake",
        "source": "same.pdf",
        "file_hash": file_hash,
        "total_pages": 1,
    }])
    monkeypatch.setattr(m, "_vector_store", store, raising=False)
    parsed = parser.ParsedDocument(
        source_path="same.pdf", total_pages=1, pages=[],
        doc_metadata={"source": "same.pdf"},
    )
    monkeypatch.setattr(m, "parse_document", lambda *a, **k: parsed)
    monkeypatch.setattr(m, "chunk_document", lambda *a, **k: [TextChunk(
        chunk_id="same.pdf_p1_0",
        text="clean text",
        token_len=1,
        metadata={"source": "same.pdf", "page_number": 1, "total_pages": 1},
    )])

    resp = TestClient(m.app).post("/ingest", files=_upload("same.pdf", content))

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert store.index_calls == 1


# ── corrupted / encrypted PDF handling ────────────────────────────────────────

@pytest.mark.parametrize(
    "name,content",
    [
        ("corrupt.pdf", b"this is not a pdf at all"),
        ("truncated.pdf", b"%PDF-1.7\nnot enough structure"),
    ],
)
def test_corrupted_or_non_pdf_returns_clean_error_and_cleans_up(
    monkeypatch, tmp_path, name, content
):
    monkeypatch.setattr(m, "_vector_store", _FakeStore(), raising=False)

    resp = TestClient(m.app).post("/ingest", files=_upload(name, content))

    assert resp.status_code in (400, 422)
    assert resp.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_encrypted_pdf_returns_clean_error_and_cleans_up(monkeypatch, tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    encrypted = _make_encrypted_pdf(source_dir / "locked.pdf")
    monkeypatch.setattr(m, "_vector_store", _FakeStore(), raising=False)

    resp = TestClient(m.app).post("/ingest", files=_upload("locked.pdf", encrypted))

    assert resp.status_code in (400, 422)
    detail = resp.json()["detail"].lower()
    assert "encrypted" in detail or "password" in detail
    # The only remaining directory is our source-fixture dir; the upload root
    # holds no locked.pdf partial.
    assert not (tmp_path / "locked.pdf").exists()


def test_parser_raises_typed_error_for_encrypted_pdf(tmp_path):
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    encrypted = _make_encrypted_pdf(source_dir / "locked.pdf")

    with pytest.raises(DocumentParseError) as exc:
        parser.parse_document(source_dir / "locked.pdf")

    assert exc.value.details.get("reason") == "encrypted"


def test_parser_raises_typed_error_for_corrupt_bytes(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"plain text masquerading as a pdf")

    with pytest.raises(DocumentParseError) as exc:
        parser.parse_document(bad)

    assert exc.value.details.get("reason") == "not_pdf"


# ── per-page OCR ──────────────────────────────────────────────────────────────

def _make_mixed_pdf(path):
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 100),
        "Page one has a rich digital text layer that needs no OCR at all.",
    )
    page2 = doc.new_page()
    # Image/ink-only page with no extractable text layer.
    page2.draw_rect(fitz.Rect(60, 60, 320, 260), color=(0, 0, 0), fill=(0, 0, 0))
    doc.save(str(path))
    doc.close()
    return path


def test_mixed_pdf_ocr_only_runs_for_the_scanned_page(tmp_path, monkeypatch):
    calls = []

    monkeypatch.setattr(parser, "resolve_engine", lambda *_a, **_k: "tesseract")

    def fake_ocr(image, **_kwargs):
        calls.append(image)
        return OCRResult(
            text="OCR recovered page two text",
            engine="tesseract",
            mean_confidence=0.8,
        )

    monkeypatch.setattr(parser, "ocr_image", fake_ocr)

    parsed = parser.parse_document(str(_make_mixed_pdf(tmp_path / "mixed.pdf")))

    assert len(calls) == 1
    assert parsed.doc_metadata["ocr_pages"] == 1
    assert parsed.doc_metadata["ocr_engine"] == "tesseract"

    page1, page2 = parsed.pages
    assert "digital text layer" in page1.raw_text
    assert page1.metadata["ocr_engine"] is None
    assert page2.raw_text == "OCR recovered page two text"
    assert page2.metadata["ocr_engine"] == "tesseract"
    assert page2.metadata["ocr_confidence"] == 0.8


def test_whitespace_only_page_is_skipped_gracefully(tmp_path, monkeypatch):
    doc = fitz.open()
    doc.new_page()  # blank
    page = doc.new_page()
    page.insert_text((72, 100), "Second page has real selectable text content.")
    path = tmp_path / "blank_first.pdf"
    doc.save(str(path))
    doc.close()

    monkeypatch.setattr(parser, "resolve_engine", lambda *_a, **_k: "tesseract")
    monkeypatch.setattr(parser, "ocr_image", lambda *_a, **_k: OCRResult(
        text="   \n\t ", engine="tesseract", mean_confidence=None
    ))

    parsed = parser.parse_document(str(path))

    assert parsed.pages[0].raw_text == ""
    assert parsed.pages[0].normalized_text == ""
    assert parsed.doc_metadata["ocr_pages"] == 0
    assert "selectable text" in parsed.pages[1].raw_text


# ── batched embeddings ────────────────────────────────────────────────────────

def test_embed_chunks_uses_configured_batch_size(monkeypatch):
    encoded_batches: list[list[str]] = []

    class FakeModel:
        def encode(self, texts, batch_size, max_length, return_dense,
                   return_sparse, return_colbert_vecs):
            encoded_batches.append(list(texts))
            return {
                "dense_vecs": np.zeros(
                    (len(texts), embeddings.EMBEDDING_DIM), dtype=np.float32
                ),
                "lexical_weights": [{} for _ in texts],
            }

    monkeypatch.setattr(embeddings, "get_model", lambda: FakeModel())
    monkeypatch.setattr(embeddings, "EMBED_BATCH_SIZE", 2)
    monkeypatch.delenv("EMBED_BATCH_SIZE", raising=False)

    chunks = [
        TextChunk(
            chunk_id=f"doc.pdf_p1_{i}",
            text=f"chunk number {i}",
            token_len=3,
            metadata={"source": "doc.pdf", "page_number": 1},
        )
        for i in range(5)
    ]

    vectors = embeddings.embed_chunks(chunks, show_progress=False)

    assert vectors.shape == (5, embeddings.EMBEDDING_DIM)
    assert [len(batch) for batch in encoded_batches] == [2, 2, 1]
    assert encoded_batches[0] == ["chunk number 0", "chunk number 1"]
