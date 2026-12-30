"""Query expansion, multi-query fusion, and filtered workspace retrieval."""
from __future__ import annotations

import json
from contextlib import contextmanager

import httpx
import pytest

from ingestion.normalizer import normalize
from retrieval import query_expansion as qe
from retrieval.hybrid import fuse_query_rankings
from tests.test_workspaces import ALPHA, BETA, GAMMA, ask, env, pdf, upload, workspace  # noqa: F401


@pytest.fixture(autouse=True)
def clear_expansion_cache():
    qe.clear_cache()
    yield
    qe.clear_cache()


class StreamResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield json.dumps({"message": {"content": self.content}, "done": True})


def mock_stream(monkeypatch, content=None, error=None):
    calls = []

    @contextmanager
    def stream(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        if error:
            raise error
        yield StreamResponse(content)

    monkeypatch.setattr(qe.httpx, "stream", stream)
    return calls


def test_llm_expansion_uses_local_ollama_and_caches(monkeypatch):
    calls = mock_stream(monkeypatch, "ఆత్మ అంటే ఏమిటి")
    result = qe.expand_query("What is the soul?", mode="llm", model="local-model")
    assert result.method == "llm"
    assert result.queries[0] == "ఆత్మ అంటే ఏమిటి"
    assert any("ఆత్మ" == q for q in result.queries[1:])
    assert calls[0]["url"] == f"{qe.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    assert calls[0]["json"]["model"] == "local-model"

    again = qe.expand_query("What is the soul?", mode="llm", model="local-model")
    assert again == result
    assert len(calls) == 1


@pytest.mark.parametrize(
    "error",
    [httpx.ReadTimeout("timeout"), httpx.ConnectError("offline")],
)
def test_llm_failure_uses_deterministic_fallback(monkeypatch, error):
    mock_stream(monkeypatch, error=error)
    result = qe.expand_query("What is the ocean?", mode="llm")
    assert result.method == "fallback"
    assert any("సముద్రం" in q for q in result.queries)


def test_invalid_llm_output_falls_back(monkeypatch):
    mock_stream(monkeypatch, "This is not a Telugu translation")
    result = qe.expand_query("What is the river?", mode="llm")
    assert result.method == "fallback"
    assert any("నది" in q for q in result.queries)


def test_fallback_and_disabled_modes_do_not_call_llm(monkeypatch):
    calls = mock_stream(monkeypatch, error=AssertionError("unexpected call"))
    monkeypatch.setenv("V2_QUERY_EXPANSION", "off")
    assert qe.expand_query("What is the mind?") == qe.Expansion([], "off")

    monkeypatch.setenv("V2_QUERY_EXPANSION", "fallback")
    telugu = qe.expand_query("మనస్సు అంటే ఏమిటి?")
    assert telugu.method == "fallback"
    assert any("mind" in q for q in telugu.queries)

    from ingestion.normalizer import normalize
    raw = "manasu ante enti"
    tenglish = qe.expand_query(normalize(raw), original_query=raw)
    assert "మనసు అంటే ఏంటి" in tenglish.queries
    assert raw in tenglish.queries
    assert calls == []


def test_multi_query_rrf():
    fused = fuse_query_rankings(
        [["a", "b", "b", "c"], ["b", "d"], ["b", "a"]],
        [1.0, 0.5, 0.5],
        k=60,
    )
    scores = dict(fused)
    assert fused[0][0] == "b"
    assert scores["a"] == pytest.approx(1 / 61 + 0.5 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 0.5 / 61 + 0.5 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert fuse_query_rankings([]) == []
    with pytest.raises(ValueError):
        fuse_query_rankings([["a"]], [1.0, 2.0])


def test_expanded_queries_respect_workspace_and_document_filters(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    a, b = workspace(client, "A"), workspace(client, "B")
    first, second = upload(
        client, a, ("alpha.pdf", pdf(ALPHA)), ("beta.pdf", pdf(BETA))
    ).json()["documents"]
    private = upload(client, b, ("private.pdf", pdf(GAMMA))).json()["documents"][0]

    monkeypatch.setenv("V2_QUERY_EXPANSION", "llm")
    calls = mock_stream(monkeypatch, error=AssertionError("unexpected call"))
    monkeypatch.setattr(
        "backend.workspaces.expand_query",
        lambda query, **kw: qe.Expansion([GAMMA, BETA], "llm"),
    )

    response = ask(client, a, doc_ids=[first["id"]], top_k=20)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["sources_used"]
    assert {s["doc_id"] for s in body["sources_used"]} == {first["id"]}
    assert body["query_expansion"]["method"] == "llm"

    both = ask(client, a, doc_ids=[first["id"], second["id"]], top_k=20).json()
    assert {s["doc_id"] for s in both["sources_used"]} == {first["id"], second["id"]}
    assert private["id"] not in {s["doc_id"] for s in both["sources_used"]}

    assert ask(client, a, doc_ids=[private["id"]]).status_code == 404

    disabled = ask(client, a, doc_ids=[first["id"]], expand_query=False).json()
    assert disabled["query_expansion"] == {"method": "off", "queries": []}
    assert calls == []

    # The shared retriever also enforces explicit filters on every variant.
    index = manager._load(a).index
    from tests.test_workspaces import vector
    filtered = index.expanded_hybrid_search(
        ALPHA,
        [BETA, GAMMA],
        top_k=20,
        score_threshold=0.0,
        filter_by={"doc_id": second["id"]},
        embedder=vector,
    )
    assert filtered
    assert {c.metadata["doc_id"] for c in filtered} == {second["id"]}


def test_expanded_queries_with_existing_reranker(env, monkeypatch):
    from backend import workspaces as ws

    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    other = workspace(client, "Other")
    first, _ = upload(
        client, wid, ("alpha.pdf", pdf(ALPHA)), ("beta.pdf", pdf(BETA))
    ).json()["documents"]
    upload(client, other, ("private.pdf", pdf(GAMMA)))

    monkeypatch.setattr(ws.VectorStore, "_reranking_active", staticmethod(lambda: True))
    monkeypatch.setattr(
        "backend.workspaces.expand_query",
        lambda query, **kw: qe.Expansion([BETA, GAMMA], "llm"),
    )
    seen = []

    def rerank(self, query, candidates, top_k, threshold):
        seen.extend(candidates)
        return list(reversed(candidates))[:top_k]

    monkeypatch.setattr(ws.VectorStore, "_rerank", rerank)
    results, _, _ = manager.retrieve(wid, ALPHA, [first["id"]], 5, 0.0, expand=True)
    assert seen and results
    assert all(c.metadata["doc_id"] == first["id"] for c in seen + results)


def test_tenglish_content_tokens_keep_english_keywords():
    raw = (
        "Ee paper lo banglore tech & startup news ki sambandhinchina "
        "mukhyamaina vishayalu emiti?"
    )
    tokens = qe.tenglish_content_tokens(raw)
    assert tokens == ["paper", "banglore", "tech", "startup", "news",
                      "sambandhinchina", "mukhyamaina"]
    assert qe.latin_tenglish_query(raw) == raw
    records = [{"text": "Disruption: AI, Startups & Tech in Bengaluru"}]
    assert qe.latin_tenglish_supported(records, raw) is True
    assert qe.latin_tenglish_supported(records, "Ee pustakam lo atma ante emiti?") is False


def test_tenglish_latin_fallback_runs_when_transliteration_misses(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    upload(client, wid, ("paper.pdf", pdf(
        "Bengaluru startup and tech news includes AI funding and new product launches."
    )))
    raw = (
        "Ee paper lo banglore tech & startup news ki sambandhinchina "
        "mukhyamaina vishayalu emiti?"
    )
    normalized = normalize(raw, transliterate=True)
    calls = []
    original = manager._search

    def spy(index, query, top_k, threshold, expanded):
        calls.append(query)
        if query == normalized:
            return []
        return original(index, query, top_k, threshold, expanded)

    monkeypatch.setattr(manager, "_search", spy)
    chunks, _, _ = manager.retrieve(
        wid, normalized, None, 5, 0.0, original_query=raw, expand=False
    )
    assert calls[0] == normalized
    assert raw in calls
    assert chunks


def test_tenglish_latin_fallback_skips_queries_with_no_corpus_overlap(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    upload(client, wid, ("paper.pdf", pdf(ALPHA)))
    raw = "Ee pustakam lo atma ante emiti?"
    normalized = normalize(raw, transliterate=True)
    calls = []

    def spy(index, query, top_k, threshold, expanded):
        calls.append(query)
        return []

    monkeypatch.setattr(manager, "_search", spy)
    chunks, _, _ = manager.retrieve(
        wid, normalized, None, 5, 0.45, original_query=raw, expand=False
    )
    assert calls == [normalized]
    assert chunks == []
