"""Persistence and configuration tests for the vector-store layer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.exceptions import VectorStoreError
from ingestion.chunker import TextChunk
from retrieval import vector_store
from retrieval.vector_store import FAISSVectorStore, QdrantVectorStore


def _chunk(cid: str, text: str = "t", source: str = "book.pdf",
           page: int = 1, script: str = "telugu") -> TextChunk:
    return TextChunk(
        chunk_id=cid,
        text=text,
        token_len=1,
        metadata={"source": source, "page_number": page, "script": script},
    )


def _vec(*rows) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def _store(tmp_path: Path) -> FAISSVectorStore:
    return FAISSVectorStore(
        index_path=str(tmp_path / "index.faiss"),
        meta_path=str(tmp_path / "meta.json"),
        embedding_dim=3,
    )


# ── JSON metadata persistence ────────────────────────────────────────────────

def test_save_writes_utf8_json_metadata_and_round_trips(tmp_path):
    store = _store(tmp_path)
    store.add(
        [
            _chunk(
                "a",
                text="రాముడు అడవికి వెళ్ళాడు",
                source="రామాయణం.pdf",
                page=7,
                script="telugu",
            ),
            _chunk("b", text="plain ascii", source="other.pdf", page=2),
        ],
        _vec([1, 0, 0], [0, 1, 0]),
    )
    store.save()

    meta_path = Path(store.meta_path)
    raw = meta_path.read_bytes()
    # Metadata is JSON, not a pickle stream (pickle protocol magic is 0x80).
    assert not raw.startswith(b"\x80")
    assert raw.lstrip().startswith(b"[")
    assert "pickle" not in vector_store.__dict__
    decoded = json.loads(raw.decode("utf-8"))
    assert [item["chunk_id"] for item in decoded] == ["a", "b"]
    assert decoded[0]["text"] == "రాముడు అడవికి వెళ్ళాడు"
    assert decoded[0]["source"] == "రామాయణం.pdf"

    reloaded = _store(tmp_path)
    reloaded.load()
    assert reloaded.total_vectors == 2
    results = reloaded.search(_vec([1, 0, 0]), top_k=5, score_threshold=0.0)
    assert results[0].chunk_id == "a"
    assert results[0].text == "రాముడు అడవికి వెళ్ళాడు"
    assert results[0].metadata["source"] == "రామాయణం.pdf"
    assert results[0].metadata["page_number"] == 7
    assert results[0].metadata["script"] == "telugu"


def test_load_corrupted_json_metadata_raises_vector_store_error(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk("a")], _vec([1, 0, 0]))
    store.save()
    Path(store.meta_path).write_text("{not valid json", encoding="utf-8")

    reloaded = _store(tmp_path)
    with pytest.raises(VectorStoreError) as exc:
        reloaded.load()
    assert "invalid JSON" in str(exc.value)


def test_load_non_list_json_metadata_raises_vector_store_error(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk("a")], _vec([1, 0, 0]))
    store.save()
    Path(store.meta_path).write_text('{"not": "a list"}', encoding="utf-8")

    reloaded = _store(tmp_path)
    with pytest.raises(VectorStoreError):
        reloaded.load()


# ── Atomic save ──────────────────────────────────────────────────────────────

def test_save_leaves_no_temp_files_on_success(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk("a")], _vec([1, 0, 0]))
    store.save()

    leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.faiss", "meta.json"]


def test_failed_save_preserves_previous_files_and_cleans_temp_files(
    tmp_path, monkeypatch
):
    store = _store(tmp_path)
    store.add([_chunk("a", text="original")], _vec([1, 0, 0]))
    store.save()

    index_before = Path(store.index_path).read_bytes()
    meta_before = Path(store.meta_path).read_bytes()

    # Simulate a mid-save failure while writing the metadata temp file.
    store.add([_chunk("b", text="new")], _vec([0, 1, 0]))

    def _failing_dump(obj, fp, *args, **kwargs):
        fp.write('{"partial": ')
        raise OSError("disk full")

    monkeypatch.setattr(vector_store.json, "dump", _failing_dump)

    with pytest.raises(VectorStoreError):
        store.save()

    assert Path(store.index_path).read_bytes() == index_before
    assert Path(store.meta_path).read_bytes() == meta_before
    leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []

    reloaded = _store(tmp_path)
    reloaded.load()
    assert reloaded.total_vectors == 1
    assert reloaded.catalog()[0]["text"] == "original"


def test_failed_index_write_cleans_temp_files(tmp_path, monkeypatch):
    store = _store(tmp_path)
    store.add([_chunk("a")], _vec([1, 0, 0]))

    def _failing_write_index(index, path):
        Path(path).write_bytes(b"partial")
        raise RuntimeError("write failed")

    monkeypatch.setattr(vector_store.faiss, "write_index", _failing_write_index)

    with pytest.raises(VectorStoreError):
        store.save()

    assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []
    assert not Path(store.index_path).exists()
    assert not Path(store.meta_path).exists()


# ── Qdrant timeout configuration ─────────────────────────────────────────────

def test_qdrant_timeout_reads_environment(monkeypatch):
    captured = {}

    class _FakeQdrantClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(vector_store, "QDRANT_TIMEOUT_S",
                        vector_store._QDRANT_TIMEOUT_S_IMPORTED)
    monkeypatch.setenv("QDRANT_TIMEOUT_S", "42.5")
    monkeypatch.setattr(vector_store, "QdrantClient", _FakeQdrantClient)

    QdrantVectorStore()

    assert captured["timeout"] == 42.5


def test_qdrant_timeout_falls_back_to_ten_seconds(monkeypatch):
    captured = {}

    class _FakeQdrantClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(vector_store, "QDRANT_TIMEOUT_S",
                        vector_store._QDRANT_TIMEOUT_S_IMPORTED)
    monkeypatch.delenv("QDRANT_TIMEOUT_S", raising=False)
    monkeypatch.setattr(vector_store, "QdrantClient", _FakeQdrantClient)

    QdrantVectorStore()

    assert captured["timeout"] == 10.0
