"""Lightweight HTTP client for multilingual embeddings.

EMBEDDING_PROVIDER selects Cloudflare Workers AI (default) or Google Gemini.
Both providers return 1024-dimensional vectors, matching the FAISS index layout.
"""
import logging
import math
import os
import time
from typing import Union
from urllib.parse import quote

import httpx
import numpy as np
from tqdm import tqdm

from core.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
)
from core.exceptions import EmbeddingError
from ingestion.chunker import TextChunk

logger = logging.getLogger(__name__)

_DEFAULT_EMBED_BATCH_SIZE = 32
EMBEDDING_DIM: int = 1024   # Dense vector dimensionality — consumed by vector_store.py

DEFAULT_MODELS = {
    "cloudflare": "@cf/qwen/qwen3-embedding-0.6b",
    "gemini": "gemini-embedding-001",
}
_LEGACY_MODELS = {"", "BAAI/bge-m3"}
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


def _positive_int(value: object) -> int | None:
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _env_batch_size() -> int:
    """Document-chunk embedding batch size.

    Honours ``EMBED_BATCH_SIZE`` directly and falls back to the existing
    ``EMBEDDING_BATCH_SIZE`` config value, then 32.
    """
    return (
        _positive_int(os.getenv("EMBED_BATCH_SIZE"))
        or _positive_int(EMBEDDING_BATCH_SIZE)
        or _DEFAULT_EMBED_BATCH_SIZE
    )


# Module-level constant so tests/deployments can override it directly.
EMBED_BATCH_SIZE: int = _env_batch_size()


def _resolve_batch_size(batch_size: int | None) -> int:
    if batch_size is not None:
        resolved = _positive_int(batch_size)
        if resolved is None:
            raise EmbeddingError(
                "Embedding batch_size must be a positive integer.",
                details={"batch_size": batch_size},
            )
        return resolved
    # Re-read the environment at call time when explicitly configured so an
    # override takes effect without re-importing the module.
    env_override = _positive_int(os.getenv("EMBED_BATCH_SIZE"))
    if env_override is not None:
        return env_override
    return _positive_int(EMBED_BATCH_SIZE) or _DEFAULT_EMBED_BATCH_SIZE


def _env(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def get_provider() -> str:
    """Return the configured embedding provider.

    Cloudflare is the default. When no provider is explicitly selected and only
    Gemini credentials exist, Gemini is used automatically.
    """
    provider = _env("EMBEDDING_PROVIDER").lower()
    if not provider:
        cloudflare = _env("CLOUDFLARE_ACCOUNT_ID") or _env(
            "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_AUTH_TOKEN"
        )
        if not cloudflare and _env("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            return "gemini"
        return "cloudflare"
    if provider in ("google", "gemini"):
        return "gemini"
    if provider in ("cloudflare", "workers-ai"):
        return "cloudflare"
    raise EmbeddingError(
        "Unknown EMBEDDING_PROVIDER. Choose 'cloudflare' or 'gemini'."
    )


def get_model_name(provider: str | None = None) -> str:
    provider = provider or get_provider()
    explicit = _env("EMBEDDING_MODEL")
    if explicit:
        return explicit.removeprefix("models/") if provider == "gemini" else explicit
    legacy = os.getenv("EMBEDDING_MODEL_NAME", EMBEDDING_MODEL_NAME).strip()
    if legacy not in _LEGACY_MODELS:
        # Ignore a model left over from the other provider after switching.
        if provider == "cloudflare" and legacy.startswith("@cf/"):
            return legacy
        if provider == "gemini" and (
            legacy.startswith("gemini-") or legacy.startswith("models/gemini-")
        ):
            return legacy.removeprefix("models/")
    return DEFAULT_MODELS[provider]


def _credentials(provider: str) -> tuple[str, str]:
    if provider == "cloudflare":
        return (
            _env("CLOUDFLARE_ACCOUNT_ID"),
            _env("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_AUTH_TOKEN"),
        )
    return "", _env("GEMINI_API_KEY", "GOOGLE_API_KEY")


def is_configured() -> bool:
    try:
        provider = get_provider()
    except EmbeddingError:
        return False
    account, key = _credentials(provider)
    return bool(key and (account or provider != "cloudflare"))


def _timeout() -> float:
    try:
        value = float(os.getenv("EMBEDDING_TIMEOUT_S", "30"))
        if math.isfinite(value) and value > 0:
            return value
    except ValueError:
        pass
    return 30.0


class EmbeddingClient:
    """Stateless-per-call HTTP embedding client; reads credentials on demand."""

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    @property
    def max_batch_size(self) -> int:
        if self.provider == "cloudflare" and "qwen3-embedding" in self.model:
            return 32
        return 100

    def _post(self, url: str, headers: dict[str, str], payload: dict) -> dict:
        error = ""
        for attempt in range(_MAX_ATTEMPTS):
            delay = 0.5 * (2 ** attempt)
            try:
                response = httpx.post(
                    url, headers=headers, json=payload, timeout=_timeout()
                )
            except httpx.TransportError as exc:
                error = f"network error ({type(exc).__name__})"
            else:
                if 200 <= response.status_code < 300:
                    try:
                        data = response.json()
                    except ValueError:
                        raise EmbeddingError(
                            f"{self.provider} returned invalid JSON."
                        ) from None
                    if not isinstance(data, dict):
                        raise EmbeddingError(
                            f"{self.provider} returned an unexpected response."
                        )
                    return data
                error = f"HTTP {response.status_code}"
                if response.status_code not in _RETRY_STATUSES:
                    break
                try:
                    retry_after = float(response.headers.get("retry-after", ""))
                    if math.isfinite(retry_after) and retry_after >= 0:
                        delay = min(retry_after, 5.0)
                except ValueError:
                    pass
            if attempt < _MAX_ATTEMPTS - 1:
                logger.warning(
                    "Embedding request to %s failed (%s); retrying.",
                    self.provider, error,
                )
                time.sleep(delay)
        raise EmbeddingError(
            f"{self.provider} embedding request failed: {error}.",
            details={"provider": self.provider, "model": self.model},
        )

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        account, key = _credentials(self.provider)
        if self.provider == "cloudflare":
            if not account or not key:
                raise EmbeddingError(
                    "Cloudflare embeddings require CLOUDFLARE_ACCOUNT_ID and "
                    "CLOUDFLARE_API_TOKEN."
                )
        elif not key:
            raise EmbeddingError("Gemini embeddings require GEMINI_API_KEY.")

        # Providers reject empty strings; preserve row alignment with a placeholder.
        inputs = [text if text and text.strip() else " " for text in texts]
        vectors: list = []
        limit = self.max_batch_size
        for start in range(0, len(inputs), limit):
            batch = inputs[start:start + limit]
            if self.provider == "cloudflare":
                url = (
                    "https://api.cloudflare.com/client/v4/accounts/"
                    f"{quote(account, safe='')}/ai/run/{self.model}"
                )
                field = "text"
                if "qwen3-embedding" in self.model:
                    field = "queries" if is_query else "documents"
                data = self._post(
                    url,
                    {"Authorization": f"Bearer {key}"},
                    {field: batch},
                )
                if data.get("success") is False:
                    raise EmbeddingError("Cloudflare embedding request was unsuccessful.")
                result = data.get("result", data)
                try:
                    part = result["data"]
                except (KeyError, TypeError):
                    raise EmbeddingError(
                        "Cloudflare returned an unexpected embedding response."
                    ) from None
            else:
                model = f"models/{self.model.removeprefix('models/')}"
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/"
                    f"{model}:batchEmbedContents"
                )
                requests = []
                for text in batch:
                    item: dict = {
                        "model": model,
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": EMBEDDING_DIM,
                    }
                    if self.model.removeprefix("models/").startswith("gemini-embedding-2"):
                        item["content"]["parts"][0]["text"] = (
                            f"task: search result | query: {text}"
                            if is_query else f"title: none | text: {text}"
                        )
                    else:
                        item["taskType"] = (
                            "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
                        )
                    requests.append(item)
                data = self._post(
                    url, {"x-goog-api-key": key}, {"requests": requests}
                )
                try:
                    part = [item["values"] for item in data["embeddings"]]
                except (KeyError, TypeError):
                    raise EmbeddingError(
                        "Gemini returned an unexpected embedding response."
                    ) from None

            if not isinstance(part, list):
                raise EmbeddingError("Embedding provider returned an invalid vector list.")
            if len(part) != len(batch):
                raise EmbeddingError(
                    "Embedding output count does not match input count.",
                    details={"expected": len(batch), "received": len(part)},
                )
            vectors.extend(part)

        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError):
            raise EmbeddingError("Embedding provider returned invalid vectors.") from None
        if matrix.shape != (len(texts), EMBEDDING_DIM):
            raise EmbeddingError(
                "Embedding output shape does not match the expected dimensions.",
                details={
                    "expected": (len(texts), EMBEDDING_DIM),
                    "received": tuple(matrix.shape),
                },
            )
        if not np.isfinite(matrix).all():
            raise EmbeddingError("Embedding provider returned non-finite values.")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise EmbeddingError("Embedding provider returned a zero vector.")
        return np.ascontiguousarray(matrix / norms, dtype=np.float32)

    def encode(
        self,
        texts: list[str],
        batch_size: int | None = None,
        max_length: int = 512,
        return_dense: bool = True,
        return_sparse: bool = False,
        return_colbert_vecs: bool = False,
    ) -> dict:
        """Compatibility wrapper for callers of the previous model interface."""
        _check_sparse(return_sparse)
        return {"dense_vecs": self.embed(texts)}


def get_model() -> EmbeddingClient:
    """Return the configured API embedding client without making a network call."""
    provider = get_provider()
    return EmbeddingClient(provider, get_model_name(provider))


def _check_sparse(return_sparse: bool) -> None:
    if return_sparse:
        raise EmbeddingError(
            "API embedding providers return dense vectors only. "
            "Hybrid retrieval uses the separate BM25 index for lexical search."
        )


def _encode(model, texts: list[str], *, is_query: bool = False) -> np.ndarray:
    try:
        if isinstance(model, EmbeddingClient):
            return model.embed(texts, is_query=is_query)
        output = model.encode(
            texts,
            batch_size=len(texts),
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return np.asarray(output["dense_vecs"], dtype=np.float32)
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            "Embedding failed during batch encoding.",
            details={"batch_size": len(texts), "error_type": type(exc).__name__},
        ) from None


# ── Core embedding functions ───────────────────────────────────────────────────

def embed_texts(
    texts: list[str],
    batch_size: int | None = None,
    show_progress: bool = True,
    return_sparse: bool = False,
) -> Union[np.ndarray, tuple[np.ndarray, list[dict]]]:
    """
    Embeds a list of raw strings using the configured API provider.

    Args:
        texts:          List of normalized strings to embed.
        batch_size:     Number of texts per request. Defaults to
                        ``EMBED_BATCH_SIZE`` (32, env-overridable).
        show_progress:  Display tqdm progress bar.
        return_sparse:  Retained for compatibility; API providers support dense
                        vectors only.

    Returns:
        np.ndarray of shape (N, 1024), dtype float32, L2-normalized.

    Raises:
        EmbeddingError: On configuration, request, or response failure.
    """
    if not texts:
        raise EmbeddingError(
            "embed_texts() received an empty list.",
            details={"texts_count": 0},
        )

    batch_size = _resolve_batch_size(batch_size)
    _check_sparse(return_sparse)
    model = get_model()

    all_dense: list[np.ndarray] = []
    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]
    iterator = tqdm(batches, desc="Embedding batches", unit="batch") if show_progress else batches

    for batch in iterator:
        all_dense.append(_encode(model, batch))

    dense_matrix = np.vstack(all_dense)  # shape: (N, 1024)

    if dense_matrix.shape[0] != len(texts):
        raise EmbeddingError(
            "Embedding output count does not match input count.",
            details={
                "expected": len(texts),
                "received": dense_matrix.shape[0],
            },
        )

    return dense_matrix


def embed_chunks(
    chunks: list[TextChunk],
    batch_size: int | None = None,
    show_progress: bool = True,
    return_sparse: bool = False,
) -> Union[np.ndarray, tuple[np.ndarray, list[dict]]]:
    """
    Convenience wrapper — extracts `.text` from TextChunk objects
    and delegates to embed_texts().

    Args:
        chunks:         Output of ingestion.chunker.chunk_document()
        batch_size:     Texts per request. Defaults to ``EMBED_BATCH_SIZE``
                        (32, env-overridable).
        show_progress:  Display tqdm progress bar.
        return_sparse:  Retained for compatibility; dense vectors only.

    Returns:
        Same as embed_texts(). Row i corresponds to chunks[i].
    """
    if not chunks:
        raise EmbeddingError(
            "embed_chunks() received an empty chunk list.",
            details={"chunks_count": 0},
        )

    texts = [chunk.text for chunk in chunks]
    return embed_texts(texts, batch_size=batch_size,
                       show_progress=show_progress, return_sparse=return_sparse)


def embed_query(
    query: str,
    return_sparse: bool = False,
) -> Union[np.ndarray, tuple[np.ndarray, dict]]:
    """Embed a single normalized query into a vector of shape (1024,)."""
    query = query.strip()
    if not query:
        raise EmbeddingError(
            "embed_query() received an empty string.",
            details={"query": query},
        )

    _check_sparse(return_sparse)
    model = get_model()
    dense = _encode(model, [query], is_query=True)
    if dense.shape[0] != 1:
        raise EmbeddingError("Embedding output count does not match input count.")
    return dense[0]


# ── Similarity utilities ───────────────────────────────────────────────────────

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Computes cosine similarity between two vectors.
    Embedding outputs are already L2-normalized — dot product == cosine sim.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def batch_cosine_similarity(query_vec: np.ndarray, corpus_matrix: np.ndarray) -> np.ndarray:
    """
    Vectorized cosine similarity of one query against N corpus vectors.

    Args:
        query_vec:      shape (D,)
        corpus_matrix:  shape (N, D)

    Returns:
        np.ndarray of shape (N,) — similarity scores in [0, 1]
    """
    query_norm  = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    corpus_norm = corpus_matrix / (
        np.linalg.norm(corpus_matrix, axis=1, keepdims=True) + 1e-10
    )
    return corpus_norm @ query_norm   # shape: (N,)
