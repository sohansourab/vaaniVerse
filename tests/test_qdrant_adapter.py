"""Qdrant adapter tests against the qdrant-client 1.21.0 API surface.

These tests mock the client so they do not need a running Qdrant server.
The fake client exposes ``query_points`` and deliberately omits ``search``,
matching qdrant-client 1.21.0.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from core.config import VECTOR_BACKEND
from core.exceptions import VectorStoreError
from ingestion.chunker import TextChunk
from retrieval import vector_store
from retrieval.vector_store import QdrantVectorStore, VectorStore, qdrant_point_id


def _chunk(cid: str, text: str = "t", source: str = "book.pdf") -> TextChunk:
    return TextChunk(
        chunk_id=cid,
        text=text,
        token_len=1,
        metadata={"source": source, "page_number": 1, "script": "telugu"},
    )


class _FakeQdrantClient:
    """Minimal stand-in for qdrant-client 1.21.0."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.points: dict[str, dict] = {}
        self.collections = {"vaaniverse"}
        self.query_calls: list[dict] = []
        self.count_calls: list[dict] = []
        self.delete_calls: list[dict] = []
        self.fail_get_collection = False
        self.points_count_override = None

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.collections]
        )

    def create_collection(self, collection_name, vectors_config):
        self.collections.add(collection_name)

    def upsert(self, collection_name, points, wait=True):
        for point in points:
            self.points[str(point.id)] = {
                "id": point.id,
                "vector": point.vector,
                "payload": dict(point.payload or {}),
            }

    def query_points(
        self,
        collection_name,
        query=None,
        limit=10,
        score_threshold=None,
        query_filter=None,
        with_payload=True,
        **kwargs,
    ):
        self.query_calls.append({
            "collection_name": collection_name,
            "query": query,
            "limit": limit,
            "score_threshold": score_threshold,
            "query_filter": query_filter,
            "with_payload": with_payload,
        })
        hits = []
        for record in self.points.values():
            payload = record["payload"]
            if query_filter is not None:
                matched = True
                for condition in query_filter.must or []:
                    if payload.get(condition.key) != condition.match.value:
                        matched = False
                        break
                if not matched:
                    continue
            score = 0.91
            if score_threshold is not None and score < score_threshold:
                continue
            hits.append(SimpleNamespace(
                id=record["id"],
                score=score,
                payload=payload if with_payload else None,
            ))
        return SimpleNamespace(points=hits[:limit])

    def count(self, collection_name, count_filter=None, exact=True, **kwargs):
        self.count_calls.append({
            "collection_name": collection_name,
            "count_filter": count_filter,
            "exact": exact,
        })
        total = 0
        for record in self.points.values():
            payload = record["payload"]
            if count_filter is None:
                total += 1
                continue
            if all(
                payload.get(condition.key) == condition.match.value
                for condition in (count_filter.must or [])
            ):
                total += 1
        return SimpleNamespace(count=total)

    def delete(self, collection_name, points_selector, wait=True):
        self.delete_calls.append({
            "collection_name": collection_name,
            "points_selector": points_selector,
            "wait": wait,
        })
        source_filter = points_selector.filter
        remaining = {}
        for point_id, record in self.points.items():
            payload = record["payload"]
            drop = all(
                payload.get(condition.key) == condition.match.value
                for condition in (source_filter.must or [])
            )
            if not drop:
                remaining[point_id] = record
        self.points = remaining

    def get_collection(self, collection_name):
        if self.fail_get_collection:
            raise RuntimeError("qdrant unavailable")
        count = (
            self.points_count_override
            if self.points_count_override is not None
            else len(self.points)
        )
        return SimpleNamespace(points_count=count)


def _store(monkeypatch, client: _FakeQdrantClient | None = None) -> tuple[QdrantVectorStore, _FakeQdrantClient]:
    fake = client or _FakeQdrantClient()
    monkeypatch.setattr(vector_store, "QdrantClient", lambda **kwargs: fake)
    store = QdrantVectorStore(collection="vaaniverse", embedding_dim=3)
    store._client = fake
    return store, fake


def test_default_backend_remains_faiss():
    from pathlib import Path

    config_text = Path(__file__).resolve().parents[1].joinpath("core", "config.py").read_text(
        encoding="utf-8"
    )
    assert 'VECTOR_BACKEND: str = os.getenv("VECTOR_BACKEND", "faiss")' in config_text
    store = VectorStore(backend="faiss")
    assert store.backend == "faiss"
    assert VECTOR_BACKEND in {"faiss", "qdrant"}


def test_qdrant_client_1_21_has_query_points_not_search():
    from importlib.metadata import version
    from qdrant_client import QdrantClient

    assert version("qdrant-client") == "1.21.0"
    assert hasattr(QdrantClient, "query_points")
    assert not hasattr(QdrantClient, "search")


def test_search_uses_query_points(monkeypatch):
    store, fake = _store(monkeypatch)
    store.add([_chunk("a", text="alpha")], np.array([[1, 0, 0]], dtype=np.float32))

    results = store.search(
        np.array([1, 0, 0], dtype=np.float32),
        top_k=3,
        score_threshold=0.4,
        filter_by={"source": "book.pdf"},
    )

    assert len(fake.query_calls) == 1
    call = fake.query_calls[0]
    assert call["collection_name"] == "vaaniverse"
    assert call["query"] == [1.0, 0.0, 0.0]
    assert call["limit"] == 3
    assert call["score_threshold"] == 0.4
    assert call["with_payload"] is True
    assert call["query_filter"] is not None
    assert [r.chunk_id for r in results] == ["a"]
    assert results[0].text == "alpha"
    assert results[0].score == pytest.approx(0.91)


def test_point_ids_are_deterministic_uuids(monkeypatch):
    store, fake = _store(monkeypatch)
    chunk = _chunk("doc_p1_0")
    store.add([chunk], np.array([[0, 1, 0]], dtype=np.float32))

    point_id = next(iter(fake.points))
    parsed = uuid.UUID(point_id)
    assert parsed.version == 5
    assert point_id == qdrant_point_id("doc_p1_0")
    assert point_id != str(abs(hash("doc_p1_0")) % (2**63))

    restarted, restarted_fake = _store(monkeypatch)
    restarted.add([chunk], np.array([[0, 1, 0]], dtype=np.float32))
    assert next(iter(restarted_fake.points)) == point_id


def test_remove_by_source_returns_deleted_count(monkeypatch):
    store, fake = _store(monkeypatch)
    store.add(
        [
            _chunk("a", source="A.pdf"),
            _chunk("b", source="B.pdf"),
            _chunk("c", source="A.pdf"),
        ],
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
    )

    deleted = store.remove_by_source("A.pdf")

    assert deleted == 2
    assert fake.count_calls[-1]["exact"] is True
    assert len(fake.delete_calls) == 1
    assert store.total_vectors == 1
    assert store.remove_by_source("missing.pdf") == 0


def test_total_vectors_raises_instead_of_returning_zero(monkeypatch):
    store, fake = _store(monkeypatch)
    store.add([_chunk("a")], np.array([[1, 0, 0]], dtype=np.float32))
    assert store.total_vectors == 1

    fake.fail_get_collection = True
    with pytest.raises(VectorStoreError, match="Qdrant collection info failed"):
        _ = store.total_vectors

    fake.fail_get_collection = False
    fake.points_count_override = None
    fake.get_collection = lambda collection_name: SimpleNamespace(points_count=None)
    with pytest.raises(VectorStoreError, match="point count"):
        _ = store.total_vectors
