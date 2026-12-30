import logging
import math
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from html import escape
from urllib.parse import quote

import httpx
from groq import Groq

from core.config import (
    GROQ_API_KEY,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    GROQ_TEMPERATURE,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
)
from core.exceptions import LLMInferenceError
from reasoning.prompter import PromptPackage

logger = logging.getLogger(__name__)

# Provider names accepted by the API / config.
SUPPORTED_PROVIDERS: tuple[str, ...] = ("ollama", "groq")


# ── Provider reliability configuration ─────────────────────────────────────────

_DEFAULT_LLM_TIMEOUT_S = 120.0
_DEFAULT_LLM_MAX_RETRIES = 2
_DEFAULT_LLM_RETRY_BACKOFF_S = 0.5


def _positive_float_or_default(value: object, default: float) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed <= 0:
        return default
    return parsed


def _max_retries_or_default(value: object, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if parsed < 0:
        return default
    return parsed


def _env_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return _positive_float_or_default(raw, default)


def _env_max_retries(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return _max_retries_or_default(raw, default)


_IMPORTED_LLM_TIMEOUT_S = _env_positive_float("LLM_TIMEOUT_S", _DEFAULT_LLM_TIMEOUT_S)
_IMPORTED_LLM_MAX_RETRIES = _env_max_retries("LLM_MAX_RETRIES", _DEFAULT_LLM_MAX_RETRIES)
_IMPORTED_LLM_RETRY_BACKOFF_S = _env_positive_float(
    "LLM_RETRY_BACKOFF_S", _DEFAULT_LLM_RETRY_BACKOFF_S
)

# Public module-level settings (also allow explicit monkeypatching in tests).
LLM_TIMEOUT_S = _IMPORTED_LLM_TIMEOUT_S
LLM_MAX_RETRIES = _IMPORTED_LLM_MAX_RETRIES
LLM_RETRY_BACKOFF_S = _IMPORTED_LLM_RETRY_BACKOFF_S


def _resolve_timeout_s(override: float | None = None) -> float:
    if override is not None:
        return _positive_float_or_default(override, _DEFAULT_LLM_TIMEOUT_S)
    if LLM_TIMEOUT_S != _IMPORTED_LLM_TIMEOUT_S:
        return _positive_float_or_default(LLM_TIMEOUT_S, _DEFAULT_LLM_TIMEOUT_S)
    return _env_positive_float("LLM_TIMEOUT_S", _DEFAULT_LLM_TIMEOUT_S)


def _resolve_max_retries(override: int | None = None) -> int:
    if override is not None:
        return _max_retries_or_default(override, _DEFAULT_LLM_MAX_RETRIES)
    if LLM_MAX_RETRIES != _IMPORTED_LLM_MAX_RETRIES:
        return _max_retries_or_default(LLM_MAX_RETRIES, _DEFAULT_LLM_MAX_RETRIES)
    return _env_max_retries("LLM_MAX_RETRIES", _DEFAULT_LLM_MAX_RETRIES)


def _resolve_retry_backoff_s(override: float | None = None) -> float:
    if override is not None:
        return _positive_float_or_default(override, _DEFAULT_LLM_RETRY_BACKOFF_S)
    if LLM_RETRY_BACKOFF_S != _IMPORTED_LLM_RETRY_BACKOFF_S:
        return _positive_float_or_default(
            LLM_RETRY_BACKOFF_S, _DEFAULT_LLM_RETRY_BACKOFF_S
        )
    return _env_positive_float("LLM_RETRY_BACKOFF_S", _DEFAULT_LLM_RETRY_BACKOFF_S)


def _sleep(seconds: float) -> None:
    """Single indirection around time.sleep so tests can patch it out."""
    time.sleep(seconds)


def _backoff_delay_s(attempt: int, base: float) -> float:
    """Exponential backoff with jitter after 1-based failed `attempt`."""
    exponential = base * (2 ** max(0, attempt - 1))
    return exponential * random.uniform(0.5, 1.0)


def _extract_status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    # Some callers/tests use lightweight exception doubles that only put the
    # status in the message (e.g. RuntimeError("HTTP 503")).
    match = re.search(
        r"\b(?:http(?:\s+status)?|status(?:\s+code)?|code)\s*[:=]?\s*(\d{3})\b",
        str(exc),
        flags=re.IGNORECASE,
    )
    if match:
        return int(match.group(1))
    return None


def _error_type(exc: BaseException) -> str:
    status = _extract_status_code(exc)
    if status is not None:
        return f"HTTP {status}"
    return type(exc).__name__


def _is_transient_error(exc: BaseException) -> bool:
    """Retry only timeouts, network errors, HTTP 429, and HTTP 5xx."""
    status = _extract_status_code(exc)
    if status is not None:
        return status == 429 or 500 <= status < 600

    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    class_names = {cls.__name__ for cls in type(exc).__mro__}
    if class_names & {"APITimeoutError", "APIConnectionError"}:
        return True

    message = str(exc).lower()
    transient_markers = (
        "timed out",
        "timeout",
        "connection refused",
        "connection reset",
        "connection error",
        "temporarily unavailable",
        "network error",
        "rate limit",
    )
    return any(marker in message for marker in transient_markers)


def redact_api_key(value: object, api_key: str | None) -> str:
    """Remove a request-specific API key from text before logging or display."""
    text = str(value)
    if not api_key:
        return text

    variants = {
        api_key,
        escape(api_key),
        quote(api_key, safe=""),
        repr(api_key)[1:-1],
    }
    for variant in sorted(variants, key=len, reverse=True):
        if variant:
            text = text.replace(variant, "[REDACTED]")
    return text


def _log_provider_failure(
    *,
    provider: str,
    model: str,
    attempt: int,
    max_attempts: int,
    exc: BaseException,
    final: bool,
    api_key: str | None = None,
) -> None:
    logger_method = logger.error if final else logger.warning
    logger_method(
        "%s LLM request failed: provider=%s model=%s attempt=%d/%d "
        "error_type=%s transient=%s error=%s",
        "Final" if final else "Retrying",
        provider,
        model,
        attempt,
        max_attempts,
        _error_type(exc),
        _is_transient_error(exc),
        redact_api_key(exc, api_key)[:200],
    )


def _usage_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _usage_field(usage: object, name: str) -> int | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return _usage_int(usage.get(name))
    return _usage_int(getattr(usage, name, None))


_THINK_BLOCK_RE = re.compile(
    r"\s*\x3cthink\x3e.*?\x3c/think\x3e\s*",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_THINK_CLOSE_RE = re.compile(
    r"^.*\x3c/think\x3e\s*",
    re.IGNORECASE | re.DOTALL,
)


def _strip_reasoning_tags(text: str) -> str:
    """Remove leaked chain-of-thought tags before returning answer text."""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    cleaned = _LEADING_THINK_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


class ProviderOutput(str):
    """
    Per-call provider result: completion text plus token usage for that call.

    Subclasses ``str`` so callers that treat ``provider.generate()`` as plain text
    keep working, while ``Generator.generate()`` reads token usage from the
    returned value rather than shared mutable attributes on the provider.
    """

    prompt_tokens: int | None
    completion_tokens: int | None

    def __new__(
        cls,
        text: str,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> "ProviderOutput":
        instance = super().__new__(cls, text)
        instance.prompt_tokens = _usage_int(prompt_tokens)
        instance.completion_tokens = _usage_int(completion_tokens)
        return instance

    @property
    def text(self) -> str:
        return str(self)

    def __repr__(self) -> str:
        return (
            f"ProviderOutput(text={str(self)!r}, "
            f"prompt_tokens={self.prompt_tokens!r}, "
            f"completion_tokens={self.completion_tokens!r})"
        )


def _coerce_provider_output(
    result: object,
    provider_name: str,
) -> tuple[str, int | None, int | None]:
    """Normalize a provider return value into ``(text, prompt, completion)``."""
    if isinstance(result, ProviderOutput):
        return (
            str(result),
            _usage_int(result.prompt_tokens),
            _usage_int(result.completion_tokens),
        )
    if isinstance(result, str):
        # Legacy providers / test fakes may still return a plain string.
        return result, None, None
    if isinstance(result, (tuple, list)) and len(result) == 3 and isinstance(result[0], str):
        return result[0], _usage_int(result[1]), _usage_int(result[2])
    text = getattr(result, "text", None)
    if isinstance(text, str):
        return (
            text,
            _usage_int(getattr(result, "prompt_tokens", None)),
            _usage_int(getattr(result, "completion_tokens", None)),
        )
    raise LLMInferenceError(
        f"Provider '{provider_name}' returned an unsupported result type: "
        f"{type(result).__name__}.",
        details={"provider": provider_name, "result_type": type(result).__name__},
    )


def ollama_reachable(
    base_url: str   = OLLAMA_BASE_URL,
    timeout:  float = 1.0,
) -> bool:
    """
    Cheap liveness probe against an Ollama server's `/api/tags`.

    Ollama is the product default, but it is only a *possible* provider where an
    Ollama server actually exists. On a host without one — Streamlit Community
    Cloud, for instance — offering it as a choice fails at query time with a
    bare "Ollama API call failed." instead of at selection time, which reads as
    a broken app rather than a missing prerequisite.

    Never raises: an unreachable, refused, or malformed response simply means
    "no". Callers decide what to do with that.
    """
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


# ── Response dataclass ─────────────────────────────────────────────────────────

@dataclass
class GeneratedResponse:
    answer:          str
    query:           str
    model:           str
    provider:        str         # provider actually used ("ollama" | "groq")
    backend:         str         # legacy alias of `provider`, kept for compatibility
    sources_used:    list[dict]  # [{chunk_id, source, page_number, score}, ...]
    prompt_tokens:   int | None  # None when the provider does not report usage
    completion_tokens: int | None


# ══════════════════════════════════════════════════════════════════════════════
# Provider interface
# ══════════════════════════════════════════════════════════════════════════════

class LLMProvider(ABC):
    """
    Interface for a text-generation backend.

    Implementations take a user prompt (plus an optional system prompt) and
    return the model's completion as a plain string.
    """

    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Return the completion string for `prompt`."""
        raise NotImplementedError

    @property
    def model_name(self) -> str:
        return self.name


# ── Ollama provider (default) ──────────────────────────────────────────────────

class OllamaProvider(LLMProvider):
    """
    LLM inference via a local Ollama instance.
    Offline-friendly default — no data leaves the machine.
    Requires: `ollama serve` and a pulled model (e.g. `ollama pull qwen2.5:3b`).
    """

    name = "ollama"

    def __init__(
        self,
        base_url:    str   = OLLAMA_BASE_URL,
        model:       str   = OLLAMA_MODEL,
        temperature: float = OLLAMA_TEMPERATURE,
        timeout:     float | None = None,
        max_retries: int | None = None,
        retry_backoff_s: float | None = None,
    ) -> None:
        self._base_url    = base_url.rstrip("/")
        self._chat_url    = f"{self._base_url}/api/chat"
        self._model       = model
        self._temperature = temperature
        self._timeout_override = timeout
        self._max_retries_override = max_retries
        self._retry_backoff_override = retry_backoff_s

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        prompt:        str,
        *,
        system_prompt: str | None = None,
        history:       list[dict] | None = None,
        temperature:   float | None = None,
        max_tokens:    int   = 2048,
        timeout:       float | None = None,   # local inference can be slow on CPU/small GPUs
        **kwargs,
    ) -> ProviderOutput:
        """
        Sends a chat request to the local Ollama `/api/chat` endpoint.

        Retries only transient failures (timeouts, network errors, HTTP 429/5xx)
        with bounded exponential backoff. Non-transient 4xx errors fail fast.

        Raises:
            LLMInferenceError: On connection failure, timeout, non-retryable HTTP
                error, or empty response.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model":      self._model,
            "stream":     False,
            "think":      False,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
            "options": {
                "temperature": self._temperature if temperature is None else temperature,
                "num_predict": max_tokens,
                "num_ctx":     int(os.getenv("OLLAMA_NUM_CTX", "4096")),
            },
            "messages": messages,
        }

        effective_timeout = _resolve_timeout_s(
            timeout if timeout is not None else self._timeout_override
        )
        max_retries = _resolve_max_retries(self._max_retries_override)
        retry_backoff_s = _resolve_retry_backoff_s(self._retry_backoff_override)
        max_attempts = max_retries + 1

        for attempt in range(1, max_attempts + 1):
            try:
                resp = httpx.post(
                    self._chat_url, json=payload, timeout=effective_timeout
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                transient = _is_transient_error(exc)
                is_final = not transient or attempt >= max_attempts
                _log_provider_failure(
                    provider=self.name,
                    model=self._model,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    exc=exc,
                    final=is_final,
                )
                if not is_final:
                    delay = _backoff_delay_s(attempt, retry_backoff_s)
                    _sleep(delay)
                    continue

                is_timeout = isinstance(exc, (httpx.TimeoutException, TimeoutError)) or (
                    type(exc).__name__ in {"APITimeoutError"}
                )
                if is_timeout:
                    message = f"Ollama request timed out after {effective_timeout}s."
                else:
                    message = (
                        f"Ollama API call failed at {self._base_url}: {str(exc)[:200]}"
                    )
                raise LLMInferenceError(
                    message,
                    details={
                        "provider": self.name,
                        "model": self._model,
                        "base_url": self._base_url,
                        "attempts": attempt,
                        "max_attempts": max_attempts,
                        "error_type": _error_type(exc),
                        "error": str(exc),
                    },
                ) from exc

            answer = data.get("message", {}).get("content", "").strip()
            if not answer:
                raise LLMInferenceError(
                    "Ollama returned an empty response.",
                    details={"model": self._model, "raw_response": str(data)[:200]},
                )
            if str(data.get("done_reason") or "").lower() == "length":
                raise LLMInferenceError(
                    "Ollama truncated the answer at the output token limit.",
                    details={
                        "model": self._model,
                        "done_reason": data.get("done_reason"),
                        "eval_count": data.get("eval_count"),
                    },
                )

            prompt_tokens = _usage_int(data.get("prompt_eval_count"))
            completion_tokens = _usage_int(data.get("eval_count"))
            logger.info(
                f"Ollama [{self._model}] — "
                f"prompt_tokens={prompt_tokens}, "
                f"completion_tokens={completion_tokens}"
            )
            return ProviderOutput(
                answer,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        raise AssertionError("unreachable")  # pragma: no cover


# ── Groq provider (opt-in) ─────────────────────────────────────────────────────

class GroqProvider(LLMProvider):
    """
    LLM inference via the Groq API (opt-in).

    The API key is read from the environment at construction time. Construction
    never raises: a missing key fails only when `generate()` is actually called,
    so an unconfigured Groq backend cannot crash the server at startup.
    """

    name = "groq"

    def __init__(
        self,
        api_key:     str   = GROQ_API_KEY,
        model:       str   = GROQ_MODEL,
        temperature: float = GROQ_TEMPERATURE,
        max_tokens:  int   = GROQ_MAX_TOKENS,
        timeout:     float | None = None,
        max_retries: int | None = None,
        retry_backoff_s: float | None = None,
    ) -> None:
        self._api_key     = api_key
        self._model       = model
        self._temperature = temperature
        self._max_tokens  = max_tokens
        self._timeout_override = timeout
        self._max_retries_override = max_retries
        self._retry_backoff_override = retry_backoff_s
        self._client: Groq | None = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _ensure_client(self) -> Groq:
        if not self._api_key:
            raise LLMInferenceError(
                "GROQ_API_KEY is not set. Configure it to use provider 'groq'.",
                details={"provider": "groq"},
            )
        if self._client is None:
            self._client = Groq(api_key=self._api_key)
        return self._client

    def generate(
        self,
        prompt:        str,
        *,
        system_prompt: str | None = None,
        history:       list[dict] | None = None,
        timeout:       float | None = None,
        **kwargs,
    ) -> ProviderOutput:
        """
        Sends a chat request to the Groq API.

        Retries only transient failures (timeouts, network errors, HTTP 429/5xx)
        with bounded exponential backoff. Auth and other 4xx errors fail fast.

        Raises:
            LLMInferenceError: If the key is missing, on API error/timeout, or on
                an empty response.
        """
        try:
            client = self._ensure_client()
        except LLMInferenceError:
            raise
        except Exception as exc:
            raise LLMInferenceError(
                "Groq client initialization failed: "
                + redact_api_key(exc, self._api_key)[:200],
                details={"provider": self.name},
            ) from None

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})

        effective_timeout = _resolve_timeout_s(
            timeout if timeout is not None else self._timeout_override
        )
        max_retries = _resolve_max_retries(self._max_retries_override)
        retry_backoff_s = _resolve_retry_backoff_s(self._retry_backoff_override)
        max_attempts = max_retries + 1

        response = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.chat.completions.create(
                    model       = self._model,
                    messages    = messages,
                    max_tokens  = self._max_tokens,
                    temperature = self._temperature,
                    timeout     = effective_timeout,
                )
                break
            except Exception as exc:
                transient = _is_transient_error(exc)
                is_final = not transient or attempt >= max_attempts
                _log_provider_failure(
                    provider=self.name,
                    model=self._model,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    exc=exc,
                    final=is_final,
                    api_key=self._api_key,
                )
                if not is_final:
                    delay = _backoff_delay_s(attempt, retry_backoff_s)
                    _sleep(delay)
                    continue
                # The model id and the provider's own message are the two things
                # that actually explain a failure here — a retired model id, a
                # revoked key, a rate limit. A bare "Groq API call failed." tells
                # the operator nothing, and is what a dead default model looks
                # like from outside.
                safe_error = redact_api_key(exc, self._api_key)
                raise LLMInferenceError(
                    f"Groq API call failed for model '{self._model}': {safe_error[:200]}",
                    details={
                        "provider": self.name,
                        "model": self._model,
                        "attempts": attempt,
                        "max_attempts": max_attempts,
                        "error_type": _error_type(exc),
                        "error": safe_error,
                    },
                ) from (None if self._api_key and safe_error != str(exc) else exc)

        choice = response.choices[0]
        answer = _strip_reasoning_tags(choice.message.content or "")

        if not answer:
            raise LLMInferenceError(
                "Groq returned an empty response.",
                details={"model": self._model, "finish_reason": choice.finish_reason},
            )

        usage = getattr(response, "usage", None)
        prompt_tokens = _usage_field(usage, "prompt_tokens")
        completion_tokens = _usage_field(usage, "completion_tokens")
        logger.info(
            f"Groq [{self._model}] — "
            f"prompt_tokens={prompt_tokens}, "
            f"completion_tokens={completion_tokens}"
        )
        return ProviderOutput(
            answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


# ── Groq model discovery ───────────────────────────────────────────────────────

def list_groq_models(api_key: str = GROQ_API_KEY) -> list[str]:
    """
    Return the model ids the current Groq key can see.

    Groq retires model ids on its own schedule, and a retired id fails with a
    404 the operator only discovers on the first query. Exposing the live list
    lets ``/health`` and the sidebar warn before that, and lets an operator pin
    a verified id instead of guessing.

    Raises:
        LLMInferenceError: If no key is configured or the call fails.
    """
    if not api_key:
        raise LLMInferenceError(
            "GROQ_API_KEY is not set; cannot list Groq models.",
            details={"provider": "groq"},
        )
    try:
        client = Groq(api_key=api_key)
        page = client.models.list()
        return sorted({m.id for m in page.data})
    except Exception as exc:
        raise LLMInferenceError(
            f"Could not list Groq models: {str(exc)[:200]}",
            details={"error": str(exc)},
        ) from exc


def groq_model_available(model: str = GROQ_MODEL, api_key: str = GROQ_API_KEY) -> bool | None:
    """
    Whether ``model`` is in the live Groq catalogue.

    Returns None when the check cannot be made (no key, or the call failed) —
    "unknown" must not be reported as "unavailable".
    """
    if not api_key:
        return None
    try:
        return model in list_groq_models(api_key)
    except LLMInferenceError:
        return None


# ── Shared utilities ───────────────────────────────────────────────────────────

def _extract_source_metadata(package: PromptPackage) -> list[dict]:
    """
    Extracts citation-ready metadata from context chunks.
    Returned in GeneratedResponse.sources_used for API consumers to render
    source attribution without re-parsing the answer text.
    """
    return [
        {
            "chunk_id":        chunk.chunk_id,
            "source":          chunk.metadata.get("source", "unknown"),
            "page_number":     chunk.metadata.get("page_number", "?"),
            "score":           round(chunk.score, 4),
            # Dense-retrieval similarity. Equal to `score` unless a reranker
            # re-ranked the candidates, in which case `score` is the
            # cross-encoder's and this is what dense retrieval originally gave.
            "retrieval_score": round(chunk.retrieval_score, 4),
            "script":          chunk.metadata.get("script", "unknown"),
            # The passage itself, so a client can show the cited text inline
            # instead of only a filename and page number. Truncated to a
            # citation-sized excerpt; the full passage stays in the index.
            "text":            (chunk.text or "")[:1200],
        }
        for chunk in package.context_chunks
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Unified Generator (provider-agnostic facade)
# ══════════════════════════════════════════════════════════════════════════════

_PROVIDER_FACTORIES: dict[str, type[LLMProvider]] = {
    "ollama": OllamaProvider,
    "groq":   GroqProvider,
}


class Generator:
    """
    Provider-agnostic LLM generator.

    The environment-configured provider (`LLM_PROVIDER`, default "ollama") is used
    unless a per-call `provider` is supplied. Providers are constructed lazily and
    never touch the network at construction time, so startup cannot fail just
    because a backend is unconfigured or offline.

    Usage:
        generator = Generator()
        response  = generator.generate(prompt_package)                  # env default
        response  = generator.generate(prompt_package, provider="groq") # override
    """

    def __init__(self, provider: str = LLM_PROVIDER) -> None:
        self.default_provider = (provider or "ollama").lower()
        self._providers: dict[str, LLMProvider] = {}
        logger.info(f"Generator initialized. Default provider: '{self.default_provider}'")

    def get_provider(self, name: str | None = None) -> LLMProvider:
        """
        Returns a cached provider instance for `name` (defaults to the env default).

        Raises:
            LLMInferenceError: If `name` is not a supported provider.
        """
        provider_name = (name or self.default_provider).lower()
        if provider_name not in _PROVIDER_FACTORIES:
            raise LLMInferenceError(
                f"Unknown LLM provider '{provider_name}'. "
                f"Choose one of: {', '.join(_PROVIDER_FACTORIES)}.",
                details={"provider": provider_name, "supported": list(_PROVIDER_FACTORIES)},
            )
        if provider_name not in self._providers:
            self._providers[provider_name] = _PROVIDER_FACTORIES[provider_name]()
        return self._providers[provider_name]

    def generate(
        self,
        package:  PromptPackage,
        provider: str | None = None,
        *,
        groq_api_key: str | None = None,
    ) -> GeneratedResponse:
        """
        Generates an answer for `package` using the selected provider.

        Args:
            package:  PromptPackage from reasoning.prompter.
            provider: Optional per-call override ("ollama" | "groq").
                      None uses the environment default.

        Returns:
            GeneratedResponse (includes the `provider` that was used).
        """
        request_key = (groq_api_key or "").strip()
        if request_key:
            # Request-scoped provider: never store the user's key in the shared cache.
            active: LLMProvider = GroqProvider(api_key=request_key)
        else:
            active = self.get_provider(provider)
        raw_output = active.generate(
            package.user_prompt,
            system_prompt=package.system_prompt,
            history=package.history,
        )
        answer, prompt_tokens, completion_tokens = _coerce_provider_output(
            raw_output, active.name
        )
        return GeneratedResponse(
            answer            = answer,
            query             = package.query,
            model             = active.model_name,
            provider          = active.name,
            backend           = active.name,
            sources_used      = _extract_source_metadata(package),
            prompt_tokens     = prompt_tokens,
            completion_tokens = completion_tokens,
        )
