"""Optional v2 fusion and reranking."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from backend.workspaces import WorkspaceIndex
from ingestion.chunker import TextChunk
from ingestion.normalizer import normalize
from retrieval import query_expansion as qe
from retrieval import v2_reranker
from tests.test_workspaces import vector


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for name in (
        "V2_FUSION_MODE", "V2_RRF_CANDIDATES", "V2_RERANKER",
        "V2_RERANKER_CANDIDATES", "V2_RERANKER_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    v2_reranker._MODELS.clear()
    v2_reranker._FAILED.clear()
    yield
    v2_reranker._MODELS.clear()
    v2_reranker._FAILED.clear()


@pytest.fixture
def index(tmp_path, monkeypatch):
    from backend import workspaces as ws
    from retrieval import embeddings

    idx = WorkspaceIndex(tmp_path)
    texts = [f"passage number {i} about the river" for i in range(60)]
    texts[59] = "unique lexical target"
    chunks = [
        TextChunk(
            chunk_id=f"c{i}", text=text, token_len=len(text.split()),
            metadata={"page_number": i + 1, "doc_id": "a" if i < 59 else "b"},
        )
        for i, text in enumerate(texts)
    ]
    idx._store.add(chunks, np.vstack([vector(t) for t in texts]))
    monkeypatch.setattr(ws, "embed_query", vector)
    monkeypatch.setattr(
        embeddings, "embed_texts",
        lambda values, **kw: np.vstack([vector(v) for v in values]),
    )
    return idx


def test_default_fusion_preserves_existing_path(index, monkeypatch):
    from retrieval.v2_retrieval import fusion_mode

    assert fusion_mode() == "weighted"
    called = []
    original = index._hybrid_search

    def spy(*args, **kwargs):
        called.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(index, "_hybrid_search", spy)
    assert index.query("river", top_k=5, score_threshold=0)
    assert called


def test_rrf_uses_wide_dense_and_lexical_pools(index, monkeypatch):
    monkeypatch.setenv("V2_FUSION_MODE", "rrf")
    dense_calls, lexical_calls = [], []
    dense = index._store.search
    bm25 = index._bm25_index()
    lexical = bm25.search

    def dense_spy(**kwargs):
        dense_calls.append(kwargs["top_k"])
        return dense(**kwargs)

    def lexical_spy(query, top_k=30):
        lexical_calls.append((query, top_k))
        return lexical(query, top_k)

    monkeypatch.setattr(index._store, "search", dense_spy)
    monkeypatch.setattr(bm25, "search", lexical_spy)
    results = index.query(
        "river", top_k=5, score_threshold=0,
        expanded_queries=["unique lexical target"],
    )
    assert dense_calls == [50, 50]
    assert [q for q, _ in lexical_calls] == ["river", "unique lexical target"]
    assert all(k == 50 for _, k in lexical_calls)
    assert "c59" in [c.chunk_id for c in results]
    assert all("rrf_score" in c.metadata for c in results)

    filtered = index.query(
        "unique lexical target", top_k=5, score_threshold=0,
        filter_by={"doc_id": "a"},
    )
    assert filtered and all(c.metadata["doc_id"] == "a" for c in filtered)
    assert index.query("river", top_k=5, score_threshold=1.1) == []


def test_rrf_tenglish_keeps_original_and_bilingual_rewrites(monkeypatch):
    monkeypatch.setenv("V2_FUSION_MODE", "rrf")
    raw = "ghadha nidralo eruka untunda?"
    normalized = normalize(raw, transliterate=True)
    result = qe.expand_query(normalized, original_query=raw, mode="fallback")
    all_queries = [normalized, *result.queries]
    assert raw in all_queries
    assert any("గాఢ నిద్రలో" in q for q in all_queries)
    assert any("deep sleep" in q for q in all_queries)
    assert qe.expand_query(normalized, original_query=raw, mode="off").queries == []


def install_fake_cross_encoder(monkeypatch, fail=False):
    created = []

    class FakeCrossEncoder:
        def __init__(self, name, **kwargs):
            created.append((name, kwargs))
            if fail:
                raise OSError("model unavailable")
            self.pairs = []

        def predict(self, pairs, **kwargs):
            self.pairs = list(pairs)
            return np.asarray([i / max(1, len(pairs)) for i in range(len(pairs))])

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return created


def test_reranker_is_lazy_and_respects_offline_mode(index, monkeypatch):
    created = install_fake_cross_encoder(monkeypatch)
    baseline = index.query("river", top_k=5, score_threshold=0)
    assert created == []

    monkeypatch.setenv("V2_RERANKER", "on")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("V2_FUSION_MODE", "rrf")
    pool = index.query("river", top_k=30, score_threshold=0)
    assert len(created) == 1
    assert created[0][0] == "BAAI/bge-reranker-v2-m3"
    assert created[0][1]["local_files_only"] is True
    assert created[0][1]["device"] == "cpu"

    results = index.query("river", top_k=5, score_threshold=0)
    assert len(created) == 1
    assert len(results) == 5
    assert all("v2_rerank_score" in c.metadata for c in results)
    assert index.reranking_active
    model = next(iter(v2_reranker._MODELS.values()))
    assert len(model.pairs) == 30
    assert baseline and pool


def test_reranker_load_failure_falls_back(index, monkeypatch, caplog):
    monkeypatch.setenv("V2_FUSION_MODE", "rrf")
    baseline = index.query("river", top_k=5, score_threshold=0)
    created = install_fake_cross_encoder(monkeypatch, fail=True)
    monkeypatch.setenv("V2_RERANKER", "on")
    with caplog.at_level("WARNING"):
        result = index.query("river", top_k=5, score_threshold=0)
        index.query("river", top_k=5, score_threshold=0)
    assert [c.chunk_id for c in result] == [c.chunk_id for c in baseline]
    assert len(created) == 1
    assert "using un-reranked hybrid results" in caplog.text
    assert not index.reranking_active


def test_reranker_scoring_failure_falls_back(index, monkeypatch, caplog):
    monkeypatch.setenv("V2_FUSION_MODE", "rrf")
    baseline = index.query("river", top_k=5, score_threshold=0)
    install_fake_cross_encoder(monkeypatch)
    monkeypatch.setenv("V2_RERANKER", "on")
    model = v2_reranker.get_model()

    def fail(*args, **kwargs):
        raise RuntimeError("inference failed")

    monkeypatch.setattr(model, "predict", fail)
    result = index.query("river", top_k=5, score_threshold=0)
    assert [c.chunk_id for c in result] == [c.chunk_id for c in baseline]
    assert "V2 reranking failed" in caplog.text

