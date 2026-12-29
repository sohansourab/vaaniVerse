"""Optional, lazily loaded cross-encoder for VāṇiVerse v2."""
from __future__ import annotations

import logging
import math
import os
import threading

from retrieval.v2_retrieval import env_int

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_MODELS: dict[tuple, object] = {}
_FAILED: set[tuple] = set()


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    return os.getenv("V2_RERANKER", "off").strip().lower() == "on"


def candidate_count() -> int:
    return env_int("V2_RERANKER_CANDIDATES", 30)


def _settings() -> tuple:
    from core.config import RERANK_DEVICE

    model = os.getenv("V2_RERANKER_MODEL", "").strip() or "BAAI/bge-reranker-v2-m3"
    offline = _truthy(os.getenv("HF_HUB_OFFLINE")) or _truthy(os.getenv("TRANSFORMERS_OFFLINE"))
    return model, RERANK_DEVICE, offline


def get_model():
    """Return the configured model, or None after logging a loading failure."""
    if not enabled():
        return None
    with _LOCK:
        key = _settings()
        if key in _MODELS:
            return _MODELS[key]
        if key in _FAILED:
            return None
        model_name, device, offline = key
        try:
            import torch
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(
                model_name,
                device=device,
                max_length=512,
                local_files_only=offline,
                model_kwargs={"torch_dtype": torch.float32} if device == "cpu" else None,
            )
            _MODELS[key] = model
            return model
        except Exception as exc:
            _FAILED.add(key)
            logger.warning(
                "Could not load v2 reranker '%s' (%s: %s); using un-reranked hybrid results.",
                model_name, type(exc).__name__, exc,
            )
            return None


def rerank(query: str, candidates: list, top_k: int) -> tuple[list, bool]:
    """Reorder the first candidates, preserving hybrid results on failure."""
    if not candidates or not enabled():
        return candidates[:top_k], False
    model = get_model()
    if model is None:
        return candidates[:top_k], False

    limit = candidate_count()
    head = candidates[:limit]
    tail = candidates[limit:]
    try:
        import torch

        pairs = []
        for chunk in head:
            pairs.append((query, chunk.text or ""))
        raw = model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
            activation_fn=torch.nn.Sigmoid(),
        )
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if isinstance(raw, (int, float)):
            raw = [raw]
        scores = [float(s) for s in raw]
        if len(scores) != len(head) or not all(math.isfinite(s) for s in scores):
            raise ValueError("Reranker returned invalid scores.")
    except Exception as exc:
        logger.warning(
            "V2 reranking failed (%s: %s); using un-reranked hybrid results.",
            type(exc).__name__, exc,
        )
        return candidates[:top_k], False

    for chunk, score in zip(head, scores):
        chunk.metadata["v2_rerank_score"] = round(score, 6)
    ordered = [
        chunk for _, chunk in sorted(
            zip(scores, head), key=lambda pair: pair[0], reverse=True
        )
    ]
    return (ordered + tail)[:top_k], True
