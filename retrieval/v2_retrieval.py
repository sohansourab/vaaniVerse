"""Selectable candidate fusion for VāṇiVerse v2."""
from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def env_int(name: str, default: int, minimum: int = 1, maximum: int = 1000) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %d.", name, raw, default)
        return default
    if value < minimum:
        logger.warning("Invalid %s=%r; using %d.", name, raw, default)
        return default
    return min(value, maximum)


def fusion_mode() -> str:
    mode = os.getenv("V2_FUSION_MODE", "weighted").strip().lower()
    if mode in {"rrf", "weighted"}:
        return mode
    logger.warning("Invalid V2_FUSION_MODE=%r; using weighted.", mode)
    return "weighted"


def rrf_search(
    store,
    query_text: str,
    expanded_queries: list[str] | None,
    top_k: int,
    score_threshold: float,
    filter_by=None,
    *,
    embedder,
    expansion_weight: float = 1.0,
):
    """Fuse independent dense and BM25 rankings from every query variant."""
    from core.config import RRF_K
    from retrieval.hybrid import fuse_query_rankings
    from retrieval.vector_store import RetrievedChunk

    variants = [query_text]
    seen = {query_text.strip().casefold()}
    for query in expanded_queries or []:
        key = query.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            variants.append(query.strip())

    pool = max(top_k, env_int("V2_RRF_CANDIDATES", 50))
    embed = embedder
    if len(variants) > 1:
        from retrieval import embeddings
        if embed is embeddings.embed_query:
            batch = embeddings.embed_texts(variants, show_progress=False)
            precomputed = {
                q: np.asarray(v, dtype=np.float32) for q, v in zip(variants, batch)
            }
            embed = precomputed.__getitem__

    catalog = {r.get("chunk_id", ""): r for r in store.catalog()}
    bm25 = store._bm25_index()
    rankings: list[list[str]] = []
    weights: list[float] = []
    chunks: dict[str, RetrievedChunk] = {}

    def allowed(record: dict) -> bool:
        return not filter_by or all(record.get(k) == v for k, v in filter_by.items())

    for i, variant in enumerate(variants):
        weight = 1.0 if i == 0 else expansion_weight
        if weight <= 0:
            continue
        vector = np.asarray(embed(variant), dtype=np.float32)
        dense = store._store.search(
            query_vector=vector,
            top_k=pool,
            score_threshold=0.0,
            filter_by=filter_by,
        )
        if not dense or dense[0].score < score_threshold:
            if i == 0:
                return []
            continue

        lexical_limit = bm25.size if filter_by else pool
        lexical = bm25.search(variant, lexical_limit)
        lexical_ids = [
            cid for cid, _ in lexical
            if cid in catalog and allowed(catalog[cid])
        ][:pool]
        lexical_set = set(lexical_ids)

        dense_ids = []
        for chunk in dense:
            if (
                chunk.retrieval_score
                and chunk.retrieval_score < score_threshold
                and chunk.chunk_id not in lexical_set
            ):
                continue
            dense_ids.append(chunk.chunk_id)
            previous = chunks.get(chunk.chunk_id)
            if previous is None or chunk.retrieval_score > previous.retrieval_score:
                chunks[chunk.chunk_id] = chunk

        for cid in lexical_ids:
            if cid not in chunks:
                record = catalog[cid]
                chunks[cid] = RetrievedChunk(
                    chunk_id=cid,
                    text=record.get("text", ""),
                    score=0.0,
                    metadata={
                        k: v for k, v in record.items()
                        if k not in ("chunk_id", "text")
                    },
                    retrieval_score=0.0,
                )

        rankings.extend([dense_ids, lexical_ids])
        weights.extend([weight, weight])

    fused = fuse_query_rankings(rankings, weights, k=RRF_K)
    output = []
    for cid, score in fused[:top_k]:
        chunk = chunks[cid]
        chunk.metadata["hybrid_score"] = round(score, 6)
        chunk.metadata["rrf_score"] = round(score, 6)
        output.append(chunk)
    return output
