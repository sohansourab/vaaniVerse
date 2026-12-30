"""Query-embedding cache: hits, copy isolation, LRU bound, strip-only keys."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from ingestion.chunker import TextChunk
from retrieval import embeddings
from retrieval.v2_retrieval import rrf_search
from retrieval.vector_store import VectorStore


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(
        self,
        texts,
        batch_size,
        max_length,
        return_dense,
        return_sparse,
        return_colbert_vecs,
    ):
        batch = [texts] if isinstance(texts, str) else list(texts)
        self.calls.append(list(batch))
        dense = np.zeros((len(batch), embeddings.EMBEDDING_DIM), dtype=np.float32)
        for i, text in enumerate(batch):
            dense[i, 0] = float(len(text))
            dense[i, 1] = float(sum(ord(ch) for ch in text) % 997)
            dense[i, 2] = float(i)
        output = {"dense_vecs": dense}
        if return_sparse:
            output["lexical_weights"] = [{"tok": float(len(text))} for text in batch]
        return output


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embeddings, "get_model", lambda: model)
    embeddings.clear_query_embedding_cache()
    yield model
    embeddings.clear_query_embedding_cache()


def test_embed_query_second_call_is_cache_hit(fake_model):
    first = embeddings.embed_query("What is awareness?")
    second = embeddings.embed_query("What is awareness?")

    assert fake_model.calls == [["What is awareness?"]]
    np.testing.assert_array_equal(first, second)


def test_cached_query_vector_is_bitwise_identical_to_uncached_encode(fake_model):
    uncached = embeddings.embed_query("river")
    embeddings.clear_query_embedding_cache()
    fake_model.calls.clear()

    fresh = embeddings.embed_query("river")
    cached = embeddings.embed_query("river")

    assert fake_model.calls == [["river"]]
    np.testing.assert_array_equal(fresh, uncached)
    np.testing.assert_array_equal(cached, uncached)
    assert cached.dtype == np.float32


def test_cached_arrays_are_copies_callers_cannot_mutate_later_hits(fake_model):
    first = embeddings.embed_query("copy isolation")
    first[0] = 999.0
    first[1] = -1.0

    second = embeddings.embed_query("copy isolation")
    assert second[0] != 999.0
    assert second[1] != -1.0
    assert fake_model.calls == [["copy isolation"]]

    second[0] = 123.0
    third = embeddings.embed_query("copy isolation")
    assert third[0] != 123.0


def test_cache_key_is_strip_only_not_casefolded(fake_model):
    embeddings.embed_query("  Hello River  ")
    embeddings.embed_query("Hello River")
    embeddings.embed_query("hello river")
    embeddings.embed_query("Hello River ")

    assert fake_model.calls == [["Hello River"], ["hello river"]]


def test_lru_evicts_oldest_query(fake_model, monkeypatch):
    monkeypatch.setattr(embeddings, "QUERY_EMBEDDING_CACHE_SIZE", 2)

    embeddings.embed_query("alpha")
    embeddings.embed_query("beta")
    embeddings.embed_query("alpha")  # refresh alpha so beta is LRU
    embeddings.embed_query("gamma")  # evicts beta

    fake_model.calls.clear()
    embeddings.embed_query("alpha")
    embeddings.embed_query("gamma")
    embeddings.embed_query("beta")

    assert fake_model.calls == [["beta"]]


def test_return_sparse_skips_dense_query_cache(fake_model):
    dense = embeddings.embed_query("sparse query")
    sparse_dense, weights = embeddings.embed_query("sparse query", return_sparse=True)
    again_dense, again_weights = embeddings.embed_query(
        "sparse query", return_sparse=True
    )

    assert fake_model.calls == [
        ["sparse query"],
        ["sparse query"],
        ["sparse query"],
    ]
    np.testing.assert_array_equal(sparse_dense, dense)
    assert weights == again_weights == {"tok": float(len("sparse query"))}

    fake_model.calls.clear()
    cached = embeddings.embed_query("sparse query")
    assert fake_model.calls == []
    np.testing.assert_array_equal(cached, dense)


def test_query_variant_batch_second_retrieval_does_not_reencode(fake_model):
    variants = ["What is awareness?", "ఎరుక అంటే ఏమిటి?", "awareness meaning"]

    first = embeddings.embed_query_texts(variants)
    second = embeddings.embed_query_texts(variants)

    assert fake_model.calls == [variants]
    np.testing.assert_array_equal(first, second)


def test_query_variant_batch_encodes_only_cache_misses(fake_model):
    embeddings.embed_query("What is awareness?")
    fake_model.calls.clear()

    variants = ["What is awareness?", "expanded variant"]
    embeddings.embed_query_texts(variants)

    assert fake_model.calls == [["expanded variant"]]


def test_ingest_embed_texts_does_not_use_or_fill_query_cache(fake_model):
    embeddings.embed_query("shared string")
    fake_model.calls.clear()

    embeddings.embed_texts(["shared string", "chunk two"], show_progress=False)
    embeddings.embed_texts(["shared string", "chunk two"], show_progress=False)

    assert fake_model.calls == [
        ["shared string", "chunk two"],
        ["shared string", "chunk two"],
    ]

    fake_model.calls.clear()
    embeddings.embed_query("chunk two")
    assert fake_model.calls == [["chunk two"]]


def test_query_cache_is_thread_safe(fake_model):
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(20):
                vec = embeddings.embed_query("concurrent query")
                vec[0] = -5.0
        except BaseException as exc:  # noqa: BLE001 — collect for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    result = embeddings.embed_query("concurrent query")
    assert result[0] != -5.0
    assert fake_model.calls.count(["concurrent query"]) >= 1


def _seed_store() -> VectorStore:
    store = VectorStore(backend="faiss")
    chunks = [
        TextChunk(
            chunk_id="c0",
            text="awareness is the witness in deep sleep",
            token_len=7,
            metadata={"page_number": 1, "doc_id": "a"},
        ),
        TextChunk(
            chunk_id="c1",
            text="the ocean and the waves are one water",
            token_len=9,
            metadata={"page_number": 2, "doc_id": "a"},
        ),
    ]
    vectors = np.zeros((2, embeddings.EMBEDDING_DIM), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    store._store.add(chunks, vectors)
    return store


def test_expanded_hybrid_search_second_pass_does_not_reencode(fake_model):
    store = _seed_store()
    query = "What is awareness?"
    expanded = ["ఎరుక అంటే ఏమిటి?", "awareness meaning"]

    store.expanded_hybrid_search(
        query,
        expanded,
        top_k=2,
        score_threshold=0.0,
        embedder=embeddings.embed_query,
    )
    first_calls = list(fake_model.calls)
    store.expanded_hybrid_search(
        query,
        expanded,
        top_k=2,
        score_threshold=0.0,
        embedder=embeddings.embed_query,
    )

    assert first_calls == [[query, *expanded]]
    assert fake_model.calls == first_calls


def test_rrf_search_second_pass_does_not_reencode(fake_model):
    store = _seed_store()
    query = "What is awareness?"
    expanded = ["ఎరుక అంటే ఏమిటి?", "awareness meaning"]

    rrf_search(
        store,
        query,
        expanded,
        top_k=2,
        score_threshold=0.0,
        embedder=embeddings.embed_query,
    )
    first_calls = list(fake_model.calls)
    rrf_search(
        store,
        query,
        expanded,
        top_k=2,
        score_threshold=0.0,
        embedder=embeddings.embed_query,
    )

    assert first_calls == [[query, *expanded]]
    assert fake_model.calls == first_calls
