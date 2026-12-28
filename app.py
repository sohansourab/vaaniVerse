# Gradio entrypoint for a CPU-only VāṇiVerse deployment (Azure Container Apps).
# A thin "Reading Room" UI over the existing ingestion, retrieval, and reasoning
# modules. The FastAPI service, Streamlit UI, tests, and core logic are unchanged.

import contextvars
import hashlib
import html
import logging
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load a local .env when present, then apply container-friendly defaults.
# Real environment variables always win.
load_dotenv()

os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("GROQ_MODEL", "qwen/qwen3.8-27b")
os.environ.setdefault("VECTOR_BACKEND", "faiss")
os.environ.setdefault("HYBRID_ENABLED", "true")
os.environ.setdefault("SCORE_THRESHOLD_TELUGU", "0.41")
os.environ.setdefault("SCORE_THRESHOLD_ROMAN", "0.40")
os.environ.setdefault("OCR_DPI", "300")
os.environ.setdefault("EMBEDDING_DEVICE", "cpu")

import gradio as gr

from core import config
from core.exceptions import (
    DocumentParseError,
    IndexNotFoundError,
    LLMInferenceError,
    OCREngineError,
    UnsupportedFileTypeError,
)
from ingestion.chunker import chunk_document
from ingestion.normalizer import detect_script, normalize
from ingestion.parser import PIPELINE_VERSION, parse_document
from reasoning.generator import GeneratedResponse, Generator, GroqProvider
from reasoning.prompter import PromptPackage, build_no_result_prompt, build_prompt
from reasoning.verify import verify_answer
from retrieval.vector_store import VectorStore

try:
    from tinyasr import Model as TinyASRModel
except ImportError:
    TinyASRModel = None

logger = logging.getLogger("vaaniverse.app")

# ══════════════════════════════════════════════════════════════════════════════
# Shared state
# ══════════════════════════════════════════════════════════════════════════════

_INIT_LOCK = threading.Lock()
_STORE_LOCK = threading.RLock()
_ASR_LOCK = threading.Lock()
_store: VectorStore | None = None
_generator: Generator | None = None
_store_error: str | None = None
_asr_models: dict[str, Any] = {}

_EXAMPLE_QUERIES = [
    "నేను ఎవరు?",
    "eruka ante emiti?",
    "What is awareness?",
    "Who is the current Chief Minister of Andhra Pradesh?",
]

_SNIPPET_CHARS = 420
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

# tinyasr pack IDs, not ISO language codes. Telugu lives in the Dravidian pack.
_VOICE_PACKS = {
    "te": ("ta-te-kn-ml", "te"),
    "en": ("en-es-it-pt", "en"),
}
_VOICE_LANG_LABELS = {
    "Telugu": "te",
    "English": "en",
}


def _get_store() -> VectorStore:
    """Create the vector store once and load the persisted index if present."""
    global _store, _store_error
    if _store is None:
        with _INIT_LOCK:
            if _store is None:
                store = VectorStore()
                try:
                    store.load()
                except IndexNotFoundError:
                    # First run: an empty index is valid until a PDF is ingested.
                    pass
                except Exception as exc:  # pragma: no cover - defensive
                    _store_error = str(exc)
                    logger.warning("Could not load vector index: %s", exc)
                _store = store
    return _store


def _get_generator() -> Generator:
    """Create the provider-agnostic generator lazily (never touches the network)."""
    global _generator
    if _generator is None:
        with _INIT_LOCK:
            if _generator is None:
                _generator = Generator()
    return _generator


def _provider_name() -> str:
    return (config.LLM_PROVIDER or "groq").lower()


def _normalize_groq_key(value: str | None) -> str:
    return (value or "").strip()


def _redact_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


def _provider_config_error(provider: str, groq_api_key: str | None = None) -> str | None:
    if provider != "groq":
        return None
    if _normalize_groq_key(groq_api_key) or config.GROQ_CONFIGURED:
        return None
    return (
        "Groq is selected but `GROQ_API_KEY` is not configured. Paste your own "
        "Groq key in **Use your own Groq key**, set `GROQ_API_KEY` in the "
        "environment, or set `LLM_PROVIDER=ollama`."
    )


def _index_status_markdown() -> str:
    store = _get_store()
    total = store.total_vectors
    if total == 0:
        if _store_error:
            return (
                "**Index not loaded:** "
                f"{html.escape(_store_error)}. Upload a PDF to rebuild it."
            )
        return "**Index empty.** Upload a PDF to add it to the reading room."
    sources = store.sources()
    noun = "source" if len(sources) == 1 else "sources"
    names = ", ".join(f"`{name}`" for name in sources[:4])
    extra = f" +{len(sources) - 4} more" if len(sources) > 4 else ""
    return (
        f"**Index ready:** {total} passages from {len(sources)} {noun} "
        f"({names}{extra})."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Grounded Q&A
# ══════════════════════════════════════════════════════════════════════════════


def _base_result(
    *,
    script: str,
    threshold: float,
    provider: str,
) -> dict[str, Any]:
    return {
        "answer": "",
        "script": script,
        "provider": provider,
        "model": "not called",
        "chunks_count": 0,
        "latency_ms": 0.0,
        "threshold": threshold,
        "sources": [],
        "verification": None,
    }


def _finish(result: dict[str, Any], started: float) -> dict[str, Any]:
    result["latency_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def _sources_from_package(package: PromptPackage) -> list[dict]:
    """Citation metadata matching Generator.generate(), used for BYOK answers."""
    return [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.metadata.get("source", "unknown"),
            "page_number": chunk.metadata.get("page_number", "?"),
            "score": round(chunk.score, 4),
            "retrieval_score": round(chunk.retrieval_score, 4),
            "script": chunk.metadata.get("script", "unknown"),
            "text": (chunk.text or "")[:1200],
        }
        for chunk in package.context_chunks
    ]


def _generate_with_byok(package: PromptPackage, api_key: str) -> GeneratedResponse:
    """Run Groq with a request-scoped key. The shared Generator cache is unused."""
    provider = GroqProvider(api_key=api_key)
    raw = provider.generate(
        package.user_prompt,
        system_prompt=package.system_prompt,
        history=package.history,
    )
    return GeneratedResponse(
        answer=str(raw),
        query=package.query,
        model=provider.model_name,
        provider="groq",
        backend="groq",
        sources_used=_sources_from_package(package),
        prompt_tokens=getattr(raw, "prompt_tokens", None),
        completion_tokens=getattr(raw, "completion_tokens", None),
    )


def _run_rag(
    question: str,
    raw_history: list[dict],
    groq_api_key: str | None = None,
) -> dict[str, Any]:
    """Retrieve, prompt, generate, and optionally verify citations."""
    started = time.perf_counter()
    script = detect_script(question)
    normalized_query = normalize(question, transliterate=True)
    threshold = config.threshold_for_script(script)
    byok_key = _normalize_groq_key(groq_api_key)
    provider_name = "groq" if byok_key else _provider_name()
    result = _base_result(
        script=script,
        threshold=threshold,
        provider=provider_name,
    )

    config_error = _provider_config_error(provider_name, byok_key)
    if config_error:
        result["answer"] = f"**Configuration needed:** {config_error}"
        return _finish(result, started)

    store = _get_store()
    if store.total_vectors == 0:
        result["answer"] = (
            "The reading room has no indexed passages yet. Upload a PDF in "
            "**Documents** and index it first."
        )
        return _finish(result, started)

    try:
        with _STORE_LOCK:
            chunks = store.query(
                query_text=normalized_query,
                top_k=config.TOP_K,
                score_threshold=threshold,
            )
    except IndexNotFoundError:
        result["answer"] = (
            "The index is empty. Ingest a PDF before asking a question."
        )
        return _finish(result, started)
    except Exception as exc:
        logger.exception("Retrieval failed")
        result["answer"] = f"**Retrieval failed:** {html.escape(str(exc))}"
        return _finish(result, started)

    generator = _get_generator()
    try:
        if not chunks:
            prompt = build_no_result_prompt(
                normalized_query, script, history=raw_history
            )
        else:
            prompt = build_prompt(
                normalized_query, chunks, script, history=raw_history
            )
        if byok_key:
            response = _generate_with_byok(prompt, byok_key)
        else:
            response = generator.generate(prompt, provider=provider_name)
    except LLMInferenceError as exc:
        message = _redact_secret(exc.message, byok_key)
        result["answer"] = f"**LLM error:** {html.escape(message)}"
        return _finish(result, started)
    except Exception as exc:
        logger.exception("Generation failed")
        message = _redact_secret(str(exc), byok_key)
        result["answer"] = f"**Generation failed:** {html.escape(message)}"
        return _finish(result, started)

    verification = None
    if chunks and config.CITATION_VERIFY_ENABLED:
        try:
            verification = verify_answer(
                response.answer, [chunk.text for chunk in chunks]
            ).to_dict()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Citation verification failed: %s", exc)

    result.update(
        {
            "answer": response.answer or "No answer generated.",
            "provider": response.provider or provider_name,
            "model": response.model or "unknown",
            "chunks_count": len(chunks),
            "sources": response.sources_used if chunks else [],
            "verification": verification,
        }
    )
    return _finish(result, started)


def _format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""

    rows: list[str] = []
    for index, source in enumerate(sources, start=1):
        filename = html.escape(str(source.get("source", "unknown")))
        page = html.escape(str(source.get("page_number", "?")))
        try:
            score = float(source.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0

        snippet = " ".join(str(source.get("text", "")).split())
        if len(snippet) > _SNIPPET_CHARS:
            snippet = snippet[:_SNIPPET_CHARS].rstrip() + "…"
        snippet_html = html.escape(snippet)

        rows.append(
            '<details class="vv-source">'
            f'<summary class="vv-chip vv-citation" title="{filename} — page {page}">'
            f'<span class="vv-source-number">{index}</span>'
            f'<span class="vv-source-name">{filename}</span>'
            f'<span class="vv-source-page">p. {page}</span>'
            "</summary>"
            '<div class="vv-source-body">'
            f"<b>[SOURCE {index}]</b> {filename} &middot; page {page} "
            f"&middot; score {score:.2f}"
            f'<div class="vv-source-text">{snippet_html}</div>'
            "</div>"
            "</details>"
        )

    return (
        '<div class="vv-sources">'
        f'<span class="vv-sources-label">Sources ({len(sources)})</span>'
        + "".join(rows)
        + "</div>"
    )


def _format_meta_line(result: dict[str, Any]) -> str:
    script = str(result.get("script") or "unknown")
    provider = str(result.get("provider") or "unknown")
    model = str(result.get("model") or "unknown")
    chunks = int(result.get("chunks_count") or 0)
    latency_ms = float(result.get("latency_ms") or 0.0)

    parts = [
        f"Script: {script}",
        f"Model: {provider}/{model}",
        f"Chunks retrieved: {chunks}",
        f"Latency: {latency_ms:.0f} ms",
    ]

    verification = result.get("verification")
    if isinstance(verification, dict):
        if verification.get("passed"):
            parts.append("Citations: verified")
        else:
            flagged = len(verification.get("flagged", []))
            invalid = len(verification.get("invalid_citations", []))
            parts.append(f"Citations: {flagged} flagged, {invalid} invalid")

    return "*" + " · ".join(parts) + "*"


def _format_meta_chips(result: dict[str, Any]) -> str:
    script = str(result.get("script") or "unknown")
    provider = str(result.get("provider") or "unknown")
    model = str(result.get("model") or "unknown")
    chunks = int(result.get("chunks_count") or 0)
    latency_ms = float(result.get("latency_ms") or 0.0)
    noun = "chunk" if chunks == 1 else "chunks"

    parts = [
        f"{chunks} {noun} retrieved",
        f"Script: {script}",
        f"Model: {provider}/{model}",
        f"{latency_ms:.0f} ms",
    ]
    verification = result.get("verification")
    if isinstance(verification, dict):
        if verification.get("passed"):
            parts.append("Citations: verified")
        else:
            flagged = len(verification.get("flagged", []))
            invalid = len(verification.get("invalid_citations", []))
            parts.append(f"Citations: {flagged} flagged, {invalid} invalid")

    chips = "".join(
        f'<span class="vv-chip">{html.escape(part)}</span>' for part in parts
    )
    return f'<div class="vv-meta">{chips}</div>'


def _format_assistant_message(result: dict[str, Any]) -> str:
    parts = [str(result.get("answer") or "No answer generated.").strip()]
    parts.append(_format_meta_chips(result))
    sources_html = _format_sources(result.get("sources") or [])
    if sources_html:
        parts.append(sources_html)
    return "\n\n".join(parts)


def respond(
    message: str,
    display_history: list[dict] | None,
    raw_history: list[dict] | None,
    groq_api_key: str | None = None,
) -> tuple[str, list[dict], list[dict]]:
    """Handle one chat turn from the Gradio UI."""
    message = (message or "").strip()
    display_history = list(display_history or [])
    raw_history = list(raw_history or [])

    if not message:
        return "", display_history, raw_history

    display_history.append({"role": "user", "content": message})
    result = _run_rag(message, raw_history, groq_api_key=groq_api_key)
    display_history.append(
        {"role": "assistant", "content": _format_assistant_message(result)}
    )

    raw_history.append({"role": "user", "content": message})
    raw_history.append({"role": "assistant", "content": result["answer"]})
    return "", display_history, raw_history


def clear_chat() -> tuple[list, list, str]:
    return [], [], ""


# ══════════════════════════════════════════════════════════════════════════════
# On-the-fly PDF ingestion
# ══════════════════════════════════════════════════════════════════════════════


def _safe_pdf_filename(name: str) -> str | None:
    base = Path(name).name.strip()
    if not base.lower().endswith(".pdf"):
        return None
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    stem = Path(cleaned).stem.lstrip("._-") or "document"
    if len(stem) > 100:
        stem = stem[:100]
    return f"{stem}.pdf"


def _document_error_message(exc: DocumentParseError) -> str:
    details = getattr(exc, "details", {}) or {}
    reason = details.get("reason")
    if reason == "encrypted":
        return "PDF is encrypted or password-protected and cannot be processed."
    if reason == "not_pdf":
        return "Uploaded file is not a valid PDF."
    if reason == "corrupt":
        return "PDF is corrupted or unreadable."
    return exc.message


def _ingest_failure(message: str) -> tuple[str, str]:
    return f"**Ingestion failed:** {html.escape(message)}", _index_status_markdown()


_INGEST_PROGRESS: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "vaniverse_ingest_progress", default=None
)


def _notify_ingest_progress(stage: str) -> None:
    callback = _INGEST_PROGRESS.get()
    if callback is not None:
        callback(stage)


def _ingest_pdf_file(file_path: str) -> tuple[bool, str]:
    """Parse, chunk, embed, and index one PDF on CPU.

    Returns ``(succeeded, status_or_error_message)``.
    """
    if not file_path:
        return False, "Choose a PDF file first."

    upload_path = Path(file_path)
    if not upload_path.exists():
        return False, "The uploaded file could not be read."

    filename = _safe_pdf_filename(upload_path.name)
    if filename is None:
        return False, "Only PDF files are supported."

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    size = upload_path.stat().st_size
    if size <= 0:
        return False, "The uploaded PDF is empty."
    if size > max_bytes:
        return False, f"Upload exceeds the {config.MAX_UPLOAD_MB} MB limit."

    destination = config.DATA_DIR / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if upload_path.resolve() != destination.resolve():
            shutil.copyfile(upload_path, destination)
    except Exception as exc:
        return False, f"Could not save the uploaded file: {exc}"

    hasher = hashlib.sha256()
    try:
        with open(destination, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
    except OSError as exc:
        return False, f"Could not read the uploaded file: {exc}"
    file_hash = hasher.hexdigest()

    _notify_ingest_progress("reading")
    try:
        parsed_doc = parse_document(destination, extract_images=True)
    except UnsupportedFileTypeError as exc:
        return False, exc.message
    except DocumentParseError as exc:
        return False, _document_error_message(exc)
    except OCREngineError as exc:
        return False, exc.message
    except Exception as exc:
        return False, f"Document parsing failed: {exc}"

    if parsed_doc.total_pages > config.MAX_PDF_PAGES:
        return False, (
            f"Document has {parsed_doc.total_pages} pages, over the "
            f"{config.MAX_PDF_PAGES}-page limit."
        )

    _notify_ingest_progress("indexing")
    try:
        chunks = chunk_document(parsed_doc)
    except Exception as exc:
        return False, f"Chunking failed: {exc}"

    if not chunks:
        ocr_unavailable = parsed_doc.doc_metadata.get("ocr_unavailable")
        if ocr_unavailable:
            return False, (
                "Document produced zero chunks and no OCR engine is available "
                f"({ocr_unavailable}). Install Tesseract with Telugu data, or "
                "upload a text PDF."
            )
        return False, "Document produced zero chunks. It may be empty or image-only."

    for chunk in chunks:
        chunk.metadata["file_hash"] = file_hash
        chunk.metadata["source"] = filename
        chunk.metadata["pipeline_version"] = PIPELINE_VERSION

    store = _get_store()
    try:
        with _STORE_LOCK:
            replaced = store.remove_source(filename, persist=False)
            store.index_chunks(chunks, show_progress=False, persist=True)
    except Exception as exc:
        logger.exception("Indexing failed")
        return False, f"Indexing failed: {getattr(exc, 'message', str(exc))}"

    notes = []
    if replaced:
        notes.append(f"replaced {replaced} old chunk(s)")
    ocr_pages = parsed_doc.doc_metadata.get("ocr_pages") or 0
    if ocr_pages:
        engine = parsed_doc.doc_metadata.get("ocr_engine") or "auto"
        notes.append(f"OCR ({engine}) on {ocr_pages} page(s)")
    note_text = f" {'; '.join(notes).capitalize()}." if notes else ""

    status = (
        f"**Ingested `{filename}`** — {parsed_doc.total_pages} pages, "
        f"{len(chunks)} chunks indexed.{note_text} "
        f"Index now holds {store.total_vectors} passages."
    )
    return True, status


def ingest_pdf(file_obj: Any) -> tuple[str, str]:
    """Gradio handler: normalize the upload to a plain path, then ingest."""
    if not file_obj:
        return _ingest_failure("Choose a PDF file first.")

    if isinstance(file_obj, (str, Path)):
        file_path = str(file_obj)
    else:
        file_path = str(getattr(file_obj, "name", "") or "")
    if not file_path:
        return _ingest_failure("Choose a PDF file first.")

    ok, message = _ingest_pdf_file(file_path)
    if not ok:
        return _ingest_failure(message)

    # Reload the persisted index so later queries and status labels see it,
    # and drop the BM25 cache so hybrid retrieval rebuilds from the new index.
    store = _get_store()
    try:
        with _STORE_LOCK:
            store.load()
            store._bm25 = None
    except Exception as exc:
        logger.exception("Failed to reload index after ingestion")
        return (
            f"{message} (Index reload warning: {html.escape(str(exc))})",
            _index_status_markdown(),
        )

    return message, _index_status_markdown()


# ══════════════════════════════════════════════════════════════════════════════
# Voice input (CPU tinyasr; optional on hosts without a wheel)
# ══════════════════════════════════════════════════════════════════════════════


def _asr_available() -> bool:
    return TinyASRModel is not None


def _asr_threads() -> int:
    raw = os.getenv("TINYASR_THREADS", "2")
    try:
        threads = int(raw)
    except (TypeError, ValueError):
        threads = 2
    return min(64, max(1, threads))


def _voice_language_code(label: str | None) -> str:
    return _VOICE_LANG_LABELS.get((label or "Telugu").strip(), "te")


def _audio_filepath(audio_obj: Any) -> str | None:
    if not audio_obj:
        return None
    if isinstance(audio_obj, (str, Path)):
        path = str(audio_obj)
        return path or None
    if isinstance(audio_obj, dict):
        path = str(audio_obj.get("path") or audio_obj.get("name") or "")
        return path or None
    path = str(getattr(audio_obj, "path", None) or getattr(audio_obj, "name", "") or "")
    return path or None


def _get_asr_model(language: str) -> Any:
    pack_id, _lang = _VOICE_PACKS[language]
    cached = _asr_models.get(pack_id)
    if cached is not None:
        return cached
    with _ASR_LOCK:
        cached = _asr_models.get(pack_id)
        if cached is None:
            cached = TinyASRModel(pack_id, threads=_asr_threads())
            _asr_models[pack_id] = cached
        return cached


def transcribe_voice(audio_obj: Any, language_label: str, current_question: str) -> tuple[str, str]:
    """Turn a microphone clip or uploaded recording into a question string."""
    current_question = current_question or ""
    if not _asr_available():
        return current_question, (
            "Voice input needs `tinyasr`, which is available in the Linux "
            "Docker image. Type the question instead on this machine."
        )

    file_path = _audio_filepath(audio_obj)
    if not file_path:
        return current_question, "Record or upload a short Telugu or English clip first."
    if not Path(file_path).exists():
        return current_question, "The recording could not be read."

    language = _voice_language_code(language_label)
    _pack_id, lang_code = _VOICE_PACKS[language]
    try:
        model = _get_asr_model(language)
        result = model.transcribe(file_path, language=lang_code)
        text = " ".join(str(getattr(result, "text", "") or "").split())
    except Exception as exc:
        logger.exception("Voice transcription failed")
        return current_question, f"Voice transcription failed: {html.escape(str(exc))}"

    if not text:
        return current_question, "No speech was detected. Try again, closer to the microphone."
    return text, f"Heard ({language_label}): {html.escape(text)}"


# ══════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ══════════════════════════════════════════════════════════════════════════════

_ACTIVE_PROVIDER = _provider_name()

_HEAD = """
<meta name="color-scheme" content="light">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Telugu:wght@400;500;600;700&display=swap" rel="stylesheet">
"""

_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.orange,
    neutral_hue=gr.themes.colors.stone,
    font=[
        "Inter",
        "Noto Sans Telugu",
        "ui-sans-serif",
        "system-ui",
        "-apple-system",
        "Segoe UI",
        "sans-serif",
    ],
    font_mono=["ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
    spacing_size=gr.themes.sizes.spacing_md,
    text_size=gr.themes.sizes.text_md,
).set(
    body_background_fill="#faf8f5",
    body_background_fill_dark="#faf8f5",
    body_text_color="#1f1d1a",
    body_text_color_dark="#1f1d1a",
    body_text_color_subdued="#6b655e",
    body_text_color_subdued_dark="#6b655e",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#ffffff",
    background_fill_secondary="#faf8f5",
    background_fill_secondary_dark="#faf8f5",
    border_color_primary="#e6e0d6",
    border_color_primary_dark="#e6e0d6",
    border_color_accent="#c25934",
    border_color_accent_dark="#c25934",
    color_accent="#c25934",
    color_accent_soft="#f6e9e2",
    color_accent_soft_dark="#f6e9e2",
    link_text_color="#a94b2b",
    link_text_color_dark="#a94b2b",
    link_text_color_hover="#c25934",
    link_text_color_hover_dark="#c25934",
    link_text_color_visited="#a94b2b",
    link_text_color_visited_dark="#a94b2b",
    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",
    block_border_color="#e6e0d6",
    block_border_color_dark="#e6e0d6",
    block_border_width="1px",
    block_shadow="none",
    block_shadow_dark="none",
    block_radius="16px",
    block_padding="16px",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="#6b655e",
    block_label_text_color_dark="#6b655e",
    block_label_border_width="0",
    block_label_border_width_dark="0",
    block_label_shadow="none",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_background_fill_focus="#ffffff",
    input_background_fill_focus_dark="#ffffff",
    input_border_color="#e6e0d6",
    input_border_color_dark="#e6e0d6",
    input_border_color_focus="#c25934",
    input_border_color_focus_dark="#c25934",
    input_border_width="1px",
    input_radius="12px",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(194, 89, 52, 0.14)",
    input_placeholder_color="#6b655e",
    input_placeholder_color_dark="#6b655e",
    button_primary_background_fill="#c25934",
    button_primary_background_fill_dark="#c25934",
    button_primary_background_fill_hover="#a94b2b",
    button_primary_background_fill_hover_dark="#a94b2b",
    button_primary_border_color="#c25934",
    button_primary_border_color_dark="#c25934",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_primary_text_color_hover="#ffffff",
    button_primary_text_color_hover_dark="#ffffff",
    button_primary_shadow="none",
    button_primary_shadow_hover="none",
    button_primary_shadow_active="none",
    button_primary_shadow_dark="none",
    button_primary_shadow_hover_dark="none",
    button_primary_shadow_active_dark="none",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#ffffff",
    button_secondary_background_fill_hover="#f5f0e9",
    button_secondary_background_fill_hover_dark="#f5f0e9",
    button_secondary_border_color="#e6e0d6",
    button_secondary_border_color_dark="#e6e0d6",
    button_secondary_text_color="#1f1d1a",
    button_secondary_text_color_dark="#1f1d1a",
    button_secondary_shadow="none",
    button_secondary_shadow_hover="none",
    button_secondary_shadow_active="none",
    button_secondary_shadow_dark="none",
    button_secondary_shadow_hover_dark="none",
    button_secondary_shadow_active_dark="none",
    button_large_radius="12px",
    button_medium_radius="999px",
    button_small_radius="999px",
    button_small_padding="6px 13px",
    button_small_text_size="12.5px",
    chatbot_text_size="15px",
    accordion_text_color="#1f1d1a",
    accordion_text_color_dark="#1f1d1a",
    code_background_fill="#f3eee6",
    code_background_fill_dark="#f3eee6",
    table_text_color="#1f1d1a",
    table_text_color_dark="#1f1d1a",
    table_border_color="#e6e0d6",
    table_border_color_dark="#e6e0d6",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#ffffff",
    table_odd_background_fill="#f5f0e9",
    table_odd_background_fill_dark="#f5f0e9",
    table_row_focus="#f6e9e2",
    table_row_focus_dark="#f6e9e2",
    checkbox_background_color="#ffffff",
    checkbox_background_color_dark="#ffffff",
    checkbox_border_color="#e6e0d6",
    checkbox_border_color_dark="#e6e0d6",
    checkbox_label_background_fill="#ffffff",
    checkbox_label_background_fill_dark="#ffffff",
    checkbox_label_text_color="#1f1d1a",
    checkbox_label_text_color_dark="#1f1d1a",
    shadow_drop="none",
    shadow_drop_lg="none",
    shadow_inset="none",
    shadow_spread="0",
    panel_background_fill="#ffffff",
    panel_background_fill_dark="#ffffff",
    panel_border_color="#e6e0d6",
    panel_border_color_dark="#e6e0d6",
    container_radius="18px",
)

# Mirror every light theme token so OS/browser dark mode uses the same palette.
for _attr in list(vars(_THEME)):
    if _attr.endswith("_dark") and not _attr.startswith("_"):
        _light_attr = _attr[:-5]
        if _light_attr in vars(_THEME):
            setattr(_THEME, _attr, _THEME._get_computed_value(_light_attr))


def _welcome_markdown() -> str:
    if _get_store().total_vectors == 0:
        return (
            "### Welcome to VāṇiVerse · స్వాగతం\n\n"
            "Upload a PDF in **Documents** to begin. You can ask questions in "
            "**తెలుగు**, Tenglish, or English, and each answer will link back "
            "to the passages it used.\n\n"
            "Pick a starter question below or write your own."
        )
    return (
        "### Welcome to VāṇiVerse · స్వాగతం\n\n"
        "Your documents are ready. Ask a question in **తెలుగు**, Tenglish, or "
        "English, or upload another PDF from the sidebar.\n\n"
        "Pick a starter question below or write your own."
    )


def _status_detail_html(message: str) -> str:
    text = html.escape(html.unescape(message or ""))
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


def _progress_card(stage: str, message: str = "", failed_at: str = "") -> str:
    stages = [
        ("reading", "Reading PDF"),
        ("indexing", "Indexing chunks"),
        ("ready", "Ready"),
    ]
    titles = {
        "idle": "No PDF indexed yet",
        "selected": "PDF selected",
        "reading": "Reading PDF…",
        "indexing": "Indexing chunks…",
        "ready": "Ready",
        "error": "Indexing failed",
    }
    order = [key for key, _ in stages]
    current = failed_at if stage == "error" else stage
    current_index = order.index(current) if current in order else -1
    steps = []
    for index, (key, label) in enumerate(stages):
        state = ""
        marker = str(index + 1)
        if stage == "ready" or (current_index >= 0 and index < current_index):
            state = " done"
            marker = "✓"
        elif index == current_index:
            state = " failed" if stage == "error" else " active"
            if stage == "error":
                marker = "!"
        steps.append(
            f'<span class="vv-step{state}"><span class="vv-step-marker">{marker}</span>'
            f"{label}</span>"
        )
    detail = (
        f'<div class="vv-progress-detail">{_status_detail_html(message)}</div>'
        if message
        else ""
    )
    return (
        f'<div class="vv-progress vv-progress-{stage}" role="status" aria-live="polite">'
        f'<div class="vv-progress-title"><span class="vv-status-dot"></span>'
        f"{titles.get(stage, 'Ready')}</div>"
        f'<div class="vv-steps">{"".join(steps)}</div>'
        f"{detail}</div>"
    )


def _initial_progress_card() -> str:
    if _get_store().total_vectors > 0:
        return _progress_card("ready")
    return _progress_card("idle", "Choose a PDF, then select Index PDF.")


def _select_pdf(file_obj: Any) -> str:
    if not file_obj:
        return _initial_progress_card()
    name = Path(str(file_obj if isinstance(file_obj, (str, Path)) else getattr(file_obj, "name", ""))).name
    return _progress_card("selected", f"`{name}` — select Index PDF to continue.")


def ingest_pdf_with_progress(file_obj: Any):
    """Stream indexing stages to the UI while delegating to the existing pipeline."""
    if not file_obj:
        message, status = ingest_pdf(file_obj)
        yield _progress_card("error", message, failed_at="reading"), status, gr.skip()
        return

    events: queue.Queue = queue.Queue()
    outcome: dict[str, Any] = {}

    def worker() -> None:
        token = _INGEST_PROGRESS.set(events.put)
        try:
            outcome["value"] = ingest_pdf(file_obj)
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            logger.exception("Unexpected PDF ingestion error")
            outcome["error"] = exc
        finally:
            _INGEST_PROGRESS.reset(token)
            events.put(None)

    stage = "reading"
    yield (
        _progress_card(stage, "Extracting text and applying OCR where needed."),
        gr.skip(),
        gr.skip(),
    )
    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(worker,), daemon=True).start()

    while True:
        event = events.get()
        if event is None:
            break
        if event == stage:
            continue
        stage = event
        detail = (
            "Splitting the document into passages and building the search index."
            if stage == "indexing"
            else "Extracting text and applying OCR where needed."
        )
        yield _progress_card(stage, detail), gr.skip(), gr.skip()

    if "error" in outcome:
        yield (
            _progress_card("error", html.escape(str(outcome["error"])), failed_at=stage),
            _index_status_markdown(),
            gr.skip(),
        )
        return

    message, status = outcome["value"]
    if message.startswith("**Ingestion failed:**"):
        yield _progress_card("error", message, failed_at=stage), status, gr.skip()
        return
    yield (
        _progress_card("ready", message),
        status,
        gr.update(placeholder=_welcome_markdown()),
    )


_CSS = """
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Telugu:wght@400;500;600;700&display=swap");

:root,
html,
body,
body.dark,
.dark,
.gradio-container,
.gradio-container.dark,
.dark .gradio-container {
  color-scheme: light !important;
  --vv-paper: #faf8f5;
  --vv-card: #ffffff;
  --vv-hairline: #e6e0d6;
  --vv-ink: #1f1d1a;
  --vv-muted: #6b655e;
  --vv-accent: #c25934;
  --vv-accent-hover: #a94b2b;
  --vv-accent-soft: #f8ebe4;
  --vv-font: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --body-background-fill: #faf8f5 !important;
  --body-text-color: #1f1d1a !important;
  --body-text-color-subdued: #6b655e !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #faf8f5 !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e6e0d6 !important;
  --border-color-primary: #e6e0d6 !important;
  --input-background-fill: #ffffff !important;
  --input-background-fill-focus: #ffffff !important;
  --input-background-fill-hover: #ffffff !important;
  --input-border-color: #e6e0d6 !important;
  --input-placeholder-color: #6b655e !important;
  --code-background-fill: #f3eee6 !important;
  --table-odd-background-fill: #faf8f5 !important;
  --table-even-background-fill: #ffffff !important;
  --table-text-color: #1f1d1a !important;
  --table-border-color: #e6e0d6 !important;
  --color-accent: #c25934 !important;
  --color-accent-soft: #f8ebe4 !important;
}

html, body, gradio-app {
  background: var(--vv-paper) !important;
  color: var(--vv-ink) !important;
  font-family: var(--vv-font) !important;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
  color-scheme: light !important;
}

.gradio-container {
  max-width: none !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  background: var(--vv-paper) !important;
  color: var(--vv-ink) !important;
  font-family: var(--vv-font) !important;
}

.gradio-container main.contain,
.gradio-container .main.app {
  padding: 0 !important;
}

#vaniverse-shell,
#vaniverse-shell button,
#vaniverse-shell input,
#vaniverse-shell textarea,
#vaniverse-shell select,
#vaniverse-shell label,
#vaniverse-shell .prose {
  font-family: var(--vv-font) !important;
}

.gradio-container .prose,
.gradio-container .prose :is(p, li, blockquote, td, th, h1, h2, h3, h4),
.gradio-container .md,
.gradio-container .md :is(p, li, blockquote),
#vaniverse-chat .message,
#vaniverse-chat .message-row,
#vaniverse-chat .message-row :is(div, span, p, li, summary),
.gradio-container textarea,
.gradio-container input:not([type="file"]):not([type="checkbox"]):not([type="radio"]),
.gradio-container select {
  line-height: 1.65 !important;
}

.gradio-container .prose {
  color: var(--vv-ink);
  overflow-wrap: anywhere;
}

/* Light controls, including when Gradio applies its dark class. */
.gradio-container input:not([type="file"]):not([type="checkbox"]):not([type="radio"]):not([type="range"]),
.gradio-container textarea,
.gradio-container select,
select,
option,
[role="listbox"],
[role="option"],
ul.options,
.gradio-container .dropdown-arrow,
.dark ul.options,
.dark [role="listbox"] {
  background-color: #ffffff !important;
  color: #1f1d1a !important;
  border-color: #e6e0d6 !important;
  color-scheme: light !important;
}

.gradio-container textarea::placeholder,
.gradio-container input::placeholder {
  color: #6b655e !important;
  opacity: 1 !important;
}

[role="option"]:hover,
[role="option"][aria-selected="true"],
ul.options .item:hover,
ul.options .item.active,
ul.options .item.selected {
  background-color: #f8ebe4 !important;
  color: #1f1d1a !important;
}

.gradio-container input:-webkit-autofill {
  -webkit-text-fill-color: #1f1d1a !important;
  -webkit-box-shadow: 0 0 0 1000px #ffffff inset !important;
}

code,
.prose code,
.md code,
.dark code,
.dark .md code,
.dark .prose code,
.gradio-container .md :not(pre) > code,
.gradio-container .prose :not(pre) > code {
  background: #f3eee6 !important;
  background-color: #f3eee6 !important;
  color: #1f1d1a !important;
  border: 1px solid #e6e0d6 !important;
  padding: 1px 5px;
  border-radius: 5px;
  font-size: 0.9em;
  overflow-wrap: anywhere;
}

.gradio-container :not(pre) > code {
  display: inline !important;
  margin: 0 !important;
  vertical-align: baseline;
}

pre, .dark pre {
  background: #faf8f5 !important;
  color: #1f1d1a !important;
}

.file-preview,
.file-preview-holder,
.file-preview table,
.file-preview tbody,
.file-preview tr,
.file-preview td,
.file-preview th,
.file-preview .file,
.file-preview .filename,
.file-preview .file-size,
table.file-preview,
table.file-preview tbody tr,
table.file-preview tbody tr:nth-child(odd),
table.file-preview tbody tr:nth-child(2n),
.dark .file-preview,
.dark .file-preview-holder,
.dark .file-preview table,
.dark .file-preview td,
.dark table.file-preview tbody tr,
.dark table.file-preview tbody tr:nth-child(odd),
.dark table.file-preview tbody tr:nth-child(2n),
#vaniverse-file .file-preview,
#vaniverse-file table.file-preview tbody tr {
  background: #faf8f5 !important;
  background-color: #faf8f5 !important;
  color: #1f1d1a !important;
  border-color: #e6e0d6 !important;
}

.file-preview .filename,
.file-preview .filename *,
.file-preview .file-size,
.file-preview td {
  color: #1f1d1a !important;
}

.file-preview button,
.file-preview svg {
  color: #6b655e !important;
}

footer:not(.vv-footer) {
  display: none !important;
}

#vaniverse-shell {
  max-width: 1320px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 18px 24px 12px !important;
  gap: 18px !important;
  background: transparent !important;
  box-sizing: border-box;
}

#vaniverse-shell .vv-bare,
#vaniverse-header,
#vaniverse-footer {
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  flex-grow: 0 !important;
}

/* Slim editorial header */
#vaniverse-shell .vv-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  min-height: 54px;
  padding: 8px 16px;
  background: var(--vv-card);
  border: 1px solid var(--vv-hairline);
  border-radius: 14px;
  box-sizing: border-box;
}

.vv-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.vv-monogram {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  flex: 0 0 32px;
  border-radius: 9px;
  background: var(--vv-accent);
  color: #ffffff;
  font-family: "Noto Sans Telugu", "Inter", sans-serif;
  font-size: 17px;
  font-weight: 600;
  line-height: 1.65;
}

#vaniverse-shell .vv-title {
  margin: 0 !important;
  padding: 0 !important;
  font-size: 21px !important;
  line-height: 1.4 !important;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--vv-ink);
  white-space: nowrap;
}

#vaniverse-shell .vv-subtitle {
  margin: 0 !important;
  padding: 0 0 0 12px;
  border-left: 1px solid var(--vv-hairline);
  font-size: 13px;
  line-height: 1.65 !important;
  color: var(--vv-muted);
}

.vv-runtime {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 11px;
  border: 1px solid var(--vv-hairline);
  border-radius: 999px;
  background: var(--vv-paper);
  color: var(--vv-muted);
  font-size: 12px;
  font-weight: 500;
  line-height: 1.5;
  white-space: nowrap;
}

.vv-runtime::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #5d8060;
}

.vv-notice {
  margin: 0 !important;
  padding: 10px 13px !important;
  background: #fdf3ee !important;
  border: 1px solid #f0d5c7 !important;
  border-radius: 11px !important;
}

.vv-notice p {
  margin: 0 !important;
  font-size: 13px !important;
  color: #7b3c23 !important;
}

/* Two-column workspace */
#vaniverse-layout {
  display: flex !important;
  flex-wrap: nowrap !important;
  align-items: flex-start !important;
  gap: 20px !important;
}

#vaniverse-sidebar {
  flex: 3 1 0 !important;
  min-width: 0 !important;
  width: 30% !important;
  gap: 12px !important;
}

#vaniverse-main {
  flex: 7 1 0 !important;
  min-width: 0 !important;
  width: 70% !important;
  gap: 10px !important;
}

#vaniverse-upload,
#vaniverse-language,
#vaniverse-byok,
#vaniverse-voice {
  margin: 0 !important;
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 16px !important;
  box-shadow: 0 1px 2px rgba(31, 29, 26, 0.03) !important;
  flex-grow: 0 !important;
}

#vaniverse-upload {
  padding: 16px !important;
  gap: 12px !important;
}

#vaniverse-language {
  padding: 14px 16px !important;
  gap: 10px !important;
}

#vaniverse-shell .vv-section-title {
  margin: 0 !important;
  font-size: 14px !important;
  font-weight: 650;
  color: var(--vv-ink);
  letter-spacing: -0.01em;
}

#vaniverse-shell .vv-section-note {
  margin: 3px 0 0 !important;
  font-size: 12.5px !important;
  color: var(--vv-muted);
}

#vaniverse-file {
  background: #fdfcfa !important;
  border: 1.5px dashed #d8cfc2 !important;
  border-radius: 12px !important;
  box-shadow: none !important;
  padding: 8px !important;
  transition: border-color 0.15s ease, background 0.15s ease;
}

#vaniverse-file:hover,
#vaniverse-file:focus-within {
  border-color: var(--vv-accent) !important;
  background: #fffaf6 !important;
}

#vaniverse-file,
#vaniverse-file .wrap,
#vaniverse-file .file-wrap,
#vaniverse-file [data-testid="file-upload"] {
  color: var(--vv-ink) !important;
  font-size: 13px !important;
}

#vaniverse-file .wrap,
#vaniverse-file .file-wrap {
  background: transparent !important;
}

#vaniverse-file svg {
  color: var(--vv-muted);
}

#vaniverse-ingest-button {
  width: 100% !important;
  border-radius: 10px !important;
  padding: 8px 16px !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  color: #ffffff !important;
  background: var(--vv-accent) !important;
  border: 1px solid var(--vv-accent) !important;
  box-shadow: none !important;
}

#vaniverse-ingest-button:hover {
  background: var(--vv-accent-hover) !important;
  border-color: var(--vv-accent-hover) !important;
}

#vaniverse-status-card {
  padding: 12px !important;
  gap: 8px !important;
  background: var(--vv-paper) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 12px !important;
  flex-grow: 0 !important;
}

#vaniverse-ingest-status,
#vaniverse-index-status {
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  flex-grow: 0 !important;
  min-height: 0 !important;
}

.vv-progress-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--vv-ink);
}

.vv-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #a59d92;
  flex: 0 0 8px;
}

.vv-progress-ready .vv-status-dot { background: #4f7d55; }
.vv-progress-reading .vv-status-dot,
.vv-progress-indexing .vv-status-dot,
.vv-progress-selected .vv-status-dot { background: var(--vv-accent); }
.vv-progress-error .vv-status-dot { background: #b42318; }

.vv-progress-reading .vv-status-dot,
.vv-progress-indexing .vv-status-dot {
  animation: vv-pulse 1.2s ease-in-out infinite;
}

@keyframes vv-pulse {
  50% { opacity: 0.35; }
}

.vv-steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  align-items: start;
  gap: 6px;
  margin-top: 9px;
}

#vaniverse-shell .vv-step {
  display: flex;
  align-items: flex-start;
  gap: 3px;
  padding: 5px 0 0;
  border-top: 3px solid var(--vv-hairline);
  background: transparent;
  color: var(--vv-muted);
  font-size: 11px;
  line-height: 1.5;
}

.vv-step-marker {
  display: none;
}

#vaniverse-shell .vv-steps {
  grid-template-columns: 1fr 1.25fr 0.65fr;
}

#vaniverse-shell .vv-step.active {
  border-color: var(--vv-accent);
  color: var(--vv-accent);
  font-weight: 600;
}

#vaniverse-shell .vv-step.done {
  border-color: #d9a08a;
  color: #934326;
}

#vaniverse-shell .vv-step.failed {
  border-color: #b42318;
  color: #b42318;
}

.vv-progress-detail {
  margin-top: 8px;
  font-size: 12.5px;
  line-height: 1.65 !important;
  color: var(--vv-ink);
  overflow-wrap: anywhere;
}

#vaniverse-index-status {
  padding-top: 8px !important;
  border-top: 1px solid var(--vv-hairline) !important;
}

#vaniverse-index-status p {
  margin: 0 !important;
  font-size: 12.5px !important;
  color: var(--vv-muted) !important;
}

#vaniverse-index-status strong {
  color: var(--vv-ink) !important;
  font-weight: 600 !important;
}

/* BYOK and voice */
#vaniverse-byok,
#vaniverse-voice {
  overflow: hidden !important;
  padding: 0 !important;
}

#vaniverse-byok .label-wrap,
#vaniverse-voice .label-wrap {
  padding: 12px 16px !important;
  margin: 0 !important;
  color: var(--vv-ink) !important;
  background: #ffffff !important;
  font-size: 13px !important;
  font-weight: 550 !important;
}

#vaniverse-voice .label-wrap {
  padding: 9px 14px !important;
}

#vaniverse-byok .label-wrap:hover,
#vaniverse-voice .label-wrap:hover {
  color: var(--vv-accent) !important;
}

#vaniverse-byok .label-wrap .icon,
#vaniverse-voice .label-wrap .icon {
  transform: rotate(-90deg) !important;
  font-size: 10px;
  color: var(--vv-muted);
}

#vaniverse-byok .label-wrap.open .icon,
#vaniverse-voice .label-wrap.open .icon {
  transform: rotate(0deg) !important;
}

#vaniverse-byok .label-wrap.open,
#vaniverse-voice .label-wrap.open {
  border-bottom: 1px solid var(--vv-hairline) !important;
}

#vaniverse-byok-body,
#vaniverse-voice-body {
  padding: 12px 16px 14px !important;
  gap: 10px !important;
  background: transparent !important;
}

#vaniverse-byok-body p,
#vaniverse-voice-body p,
#vaniverse-voice-status p {
  margin: 0 !important;
  font-size: 12.5px !important;
  color: var(--vv-muted) !important;
}

#vaniverse-byok-body .block,
#vaniverse-voice-body .form,
#vaniverse-byok-body .form,
#vaniverse-language .form {
  box-shadow: none !important;
}

#vaniverse-byok-body .form,
#vaniverse-language .form {
  border: none !important;
  background: transparent !important;
}

#vaniverse-groq-key {
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
}

#vaniverse-groq-key input {
  padding: 9px 12px !important;
}

#vaniverse-voice-lang {
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
}

#vaniverse-voice-lang .wrap {
  display: flex !important;
  flex-wrap: nowrap !important;
  gap: 4px !important;
  padding: 4px !important;
  background: var(--vv-paper) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 11px !important;
}

#vaniverse-voice-lang label {
  flex: 1 1 0 !important;
  justify-content: center !important;
  align-items: center !important;
  margin: 0 !important;
  padding: 6px 10px !important;
  border: 1px solid transparent !important;
  border-radius: 8px !important;
  background: transparent !important;
  color: var(--vv-ink) !important;
  box-shadow: none !important;
  cursor: pointer;
  font-size: 13px !important;
  line-height: 1.65 !important;
}

#vaniverse-voice-lang label:hover {
  background: var(--vv-accent-soft) !important;
}

#vaniverse-voice-lang label.selected,
#vaniverse-voice-lang label:has(input:checked) {
  background: var(--vv-accent) !important;
  border-color: var(--vv-accent) !important;
  color: #ffffff !important;
}

#vaniverse-voice-lang label:has(input:checked) * {
  color: #ffffff !important;
}

#vaniverse-voice-lang input[type="radio"] {
  accent-color: var(--vv-accent);
  position: absolute;
  opacity: 0;
  width: 1px;
  height: 1px;
}

#vaniverse-voice-lang label:has(input:focus-visible) {
  outline: 2px solid var(--vv-ink);
  outline-offset: 1px;
}

/* Conversation toolbar */
#vaniverse-toolbar {
  align-items: center !important;
  justify-content: space-between !important;
  flex-wrap: nowrap !important;
  gap: 12px !important;
  margin: 0 !important;
  padding: 0 2px !important;
  min-height: 32px !important;
  flex-grow: 0 !important;
}

#vaniverse-toolbar > .vv-bare {
  flex: 1 1 auto !important;
  width: auto !important;
  min-width: 0 !important;
}

button.vv-clear-btn {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  margin-left: auto !important;
  border: none !important;
  border-radius: 999px !important;
  padding: 4px 10px !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  color: var(--vv-muted) !important;
  background: transparent !important;
  box-shadow: none !important;
}

button.vv-clear-btn:hover {
  color: var(--vv-accent) !important;
  background: var(--vv-accent-soft) !important;
}

/* Chat / answer card */
#vaniverse-chat {
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 16px !important;
  box-shadow: 0 1px 2px rgba(31, 29, 26, 0.03) !important;
  padding: 10px 0 !important;
  overflow: hidden !important;
}

#vaniverse-chat > div {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

#vaniverse-chat .message-wrap {
  background: transparent !important;
  padding: 0 18px !important;
}

#vaniverse-chat .message-row {
  margin: 10px 0 !important;
}

#vaniverse-chat .message-row.bubble .message {
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  border-radius: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
  color: var(--vv-ink) !important;
}

#vaniverse-chat .top-panel {
  display: none !important;
}

#vaniverse-chat .message-buttons .icon-button-wrapper {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

#vaniverse-chat .message-buttons .icon-button {
  color: var(--vv-muted) !important;
  background: transparent !important;
}

#vaniverse-chat .message-buttons .icon-button:hover {
  color: var(--vv-accent) !important;
  background: var(--vv-accent-soft) !important;
}

#vaniverse-chat .message-row.bubble {
  max-width: 90% !important;
  padding: 14px 18px !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 16px !important;
  box-shadow: none !important;
  color: var(--vv-ink) !important;
}

#vaniverse-chat .message-row.user-row {
  align-self: flex-end !important;
  max-width: 78% !important;
  background: var(--vv-accent-soft) !important;
  border-color: #ecd7cc !important;
  border-bottom-right-radius: 5px !important;
}

#vaniverse-chat .message-row.bot-row {
  align-self: flex-start !important;
  background: var(--vv-paper) !important;
  border-color: var(--vv-hairline) !important;
  border-bottom-left-radius: 5px !important;
}

#vaniverse-chat .prose {
  font-size: 15px !important;
  color: var(--vv-ink) !important;
}

#vaniverse-chat .prose p {
  margin: 0 0 10px !important;
}

#vaniverse-chat .prose p:last-child {
  margin-bottom: 0 !important;
}

#vaniverse-chat .placeholder-content {
  align-items: center !important;
  justify-content: center !important;
  padding: 24px !important;
}

#vaniverse-chat .placeholder {
  max-width: 480px !important;
  text-align: center !important;
  color: var(--vv-muted) !important;
}

#vaniverse-chat .placeholder .prose,
#vaniverse-chat .placeholder p {
  color: var(--vv-muted) !important;
  font-size: 14px !important;
}

#vaniverse-chat .placeholder h3 {
  color: var(--vv-ink) !important;
  font-size: 23px !important;
  font-weight: 600 !important;
  letter-spacing: normal;
  margin: 0 0 12px !important;
}

/* Citation and metadata chips */
#vaniverse-chat .vv-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--vv-hairline);
}

#vaniverse-chat .vv-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 100%;
  box-sizing: border-box;
  padding: 2px 9px;
  border: 1px solid var(--vv-hairline);
  border-radius: 999px;
  background: #ffffff;
  color: var(--vv-muted);
  font-size: 11.5px !important;
  font-weight: 500;
  line-height: 1.65 !important;
  overflow-wrap: anywhere;
}

#vaniverse-chat .vv-sources {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  gap: 6px;
  margin-top: 8px;
}

#vaniverse-chat .vv-sources-label {
  align-self: center;
  margin-right: 2px;
  color: var(--vv-muted);
  font-size: 11.5px;
  font-weight: 600;
}

#vaniverse-chat details.vv-source {
  max-width: 100%;
  margin: 0;
  font-size: 12.5px;
  color: var(--vv-muted);
}

#vaniverse-chat details.vv-source > summary {
  cursor: pointer;
  list-style: none;
  background: #fffaf6;
  border-color: #ecd7cc;
  color: #934326;
}

#vaniverse-chat details.vv-source > summary::-webkit-details-marker {
  display: none;
}

#vaniverse-chat details.vv-source > summary:hover {
  background: var(--vv-accent-soft);
  border-color: var(--vv-accent);
}

#vaniverse-chat details.vv-source[open] {
  flex: 1 1 100%;
  padding: 10px 12px;
  border: 1px solid var(--vv-hairline);
  border-radius: 12px;
  background: #ffffff;
  box-sizing: border-box;
}

.vv-source-number {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--vv-accent-soft);
  font-size: 10px;
  font-weight: 700;
}

#vaniverse-chat .vv-source-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 240px;
}

.vv-source-page {
  white-space: nowrap;
  opacity: 0.85;
}

#vaniverse-chat .vv-source-body {
  margin-top: 8px;
  font-size: 12.5px;
  color: var(--vv-muted);
  line-height: 1.65 !important;
}

#vaniverse-chat .vv-source-body b {
  color: var(--vv-ink);
  font-weight: 600;
}

#vaniverse-chat .vv-source-text {
  margin-top: 4px;
  color: var(--vv-ink);
}

/* Starter prompts */
#vaniverse-chip-row {
  gap: 8px !important;
  flex-wrap: wrap !important;
  align-items: center !important;
  margin: 0 !important;
  padding: 0 2px !important;
  min-height: 0 !important;
  flex-grow: 0 !important;
}

#vaniverse-main:has(#vaniverse-chat .message-row) #vaniverse-chip-row {
  display: none !important;
}

button.example-chip {
  flex: 0 0 auto !important;
  width: auto !important;
  max-width: 100% !important;
  min-width: 0 !important;
  border-radius: 999px !important;
  padding: 5px 13px !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  line-height: 1.65 !important;
  color: var(--vv-ink) !important;
  background: #ffffff !important;
  border: 1px solid var(--vv-hairline) !important;
  box-shadow: none !important;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}

button.example-chip:hover,
button.example-chip:focus-visible,
button.example-chip:active {
  color: #ffffff !important;
  background: var(--vv-accent) !important;
  border-color: var(--vv-accent) !important;
}

/* Question input */
#vaniverse-input-row {
  gap: 10px !important;
  align-items: flex-end !important;
  flex-wrap: nowrap !important;
  margin: 0 !important;
  flex-grow: 0 !important;
}

#vaniverse-question {
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 13px !important;
  box-shadow: none !important;
  padding: 0 !important;
  overflow: hidden !important;
  min-width: 0 !important;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

#vaniverse-question:focus-within {
  border-color: var(--vv-accent) !important;
  box-shadow: 0 0 0 3px rgba(194, 89, 52, 0.14) !important;
}

.gradio-container #vaniverse-question textarea,
.gradio-container #vaniverse-question input {
  font-size: 15px !important;
  line-height: 1.65 !important;
  padding: 11px 15px !important;
  background: #ffffff !important;
  color: var(--vv-ink) !important;
  border: none !important;
  box-shadow: none !important;
  resize: none !important;
}

#vaniverse-ask {
  flex: 0 0 92px !important;
  min-width: 92px !important;
  width: 92px !important;
  height: 50px !important;
  padding: 0 18px !important;
  border-radius: 13px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  background: var(--vv-accent) !important;
  border: 1px solid var(--vv-accent) !important;
  color: #ffffff !important;
  box-shadow: none !important;
}

#vaniverse-ask:hover {
  background: var(--vv-accent-hover) !important;
  border-color: var(--vv-accent-hover) !important;
}

#vaniverse-voice audio {
  background: #ffffff !important;
  color: #1f1d1a !important;
}

#vaniverse-voice-status:not(:has(p)) {
  display: none !important;
}

#vaniverse-shell button:focus-visible,
#vaniverse-shell a:focus-visible,
#vaniverse-shell summary:focus-visible {
  outline: 2px solid var(--vv-accent) !important;
  outline-offset: 2px;
}

/* Footer */
#vaniverse-shell .vv-footer {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding-top: 12px;
  border-top: 1px solid var(--vv-hairline);
  color: var(--vv-muted);
  font-size: 11.5px;
  line-height: 1.5;
  white-space: nowrap;
}

#vaniverse-shell .vv-footer a {
  color: var(--vv-muted) !important;
  text-decoration: none;
  font-weight: 500;
}

#vaniverse-shell .vv-footer a:hover {
  color: var(--vv-accent) !important;
  text-decoration: underline;
}

@media (max-width: 850px) {
  #vaniverse-layout {
    flex-direction: column !important;
    align-items: stretch !important;
  }

  #vaniverse-sidebar,
  #vaniverse-main {
    flex: 1 1 auto !important;
    width: 100% !important;
  }

  #vaniverse-chat {
    height: 440px !important;
  }
}

@media (max-width: 640px) {
  #vaniverse-shell {
    padding: 10px 12px !important;
    gap: 12px !important;
  }

  #vaniverse-shell .vv-header {
    flex-wrap: wrap;
    gap: 6px 10px;
    padding: 9px 12px;
  }

  .vv-brand {
    flex-wrap: wrap;
    gap: 4px 8px;
  }

  #vaniverse-shell .vv-title {
    font-size: 19px !important;
  }

  #vaniverse-shell .vv-subtitle {
    padding-left: 8px;
    font-size: 12px;
  }

  .vv-runtime {
    font-size: 11px;
    padding: 2px 9px;
  }

  #vaniverse-chat {
    border-radius: 14px !important;
  }

  #vaniverse-chat .message-wrap {
    padding: 0 10px !important;
  }

  #vaniverse-chat .message-row.bubble,
  #vaniverse-chat .message-row.user-row {
    max-width: 96% !important;
    padding: 11px 13px !important;
  }

  #vaniverse-ask {
    width: 72px !important;
    min-width: 72px !important;
    flex-basis: 72px !important;
    padding: 0 8px !important;
  }

  #vaniverse-shell .vv-footer {
    gap: 4px;
    font-size: 10.5px;
  }

  #vaniverse-shell .vv-steps {
    gap: 10px;
  }
}

@media (prefers-reduced-motion: reduce) {
  #vaniverse-shell *,
  #vaniverse-shell *::before {
    animation: none !important;
    transition: none !important;
  }
}
"""

_HEADER_HTML = """
<header class="vv-header">
  <div class="vv-brand">
    <span class="vv-monogram" aria-hidden="true">వా</span>
    <h1 class="vv-title">VāṇiVerse</h1>
    <p class="vv-subtitle">Telugu &amp; English PDF RAG</p>
  </div>
  <span class="vv-runtime">CPU • BGE-M3 + Groq</span>
</header>
"""

_FOOTER_HTML = """
<div class="vv-footer">
  <a href="https://github.com/sohansourab/vaaniVerse" target="_blank" rel="noopener noreferrer">VāṇiVerse on GitHub</a>
  <span aria-hidden="true">•</span>
  <span>BYOK keys are used per request only.</span>
</div>
"""

_starter_chips: list[tuple[Any, str]] = []

with gr.Blocks(title="VāṇiVerse — Reading Room") as demo:
    with gr.Column(elem_id="vaniverse-shell"):
        gr.HTML(_HEADER_HTML, elem_id="vaniverse-header")

        _setup_error = _provider_config_error(_ACTIVE_PROVIDER)
        if _setup_error:
            gr.Markdown(
                f"**Setup needed:** {_setup_error} You can also paste a personal "
                "Groq key in the sidebar for this session.",
                elem_classes=["vv-notice"],
            )

        with gr.Row(elem_id="vaniverse-layout"):
            with gr.Column(scale=3, min_width=0, elem_id="vaniverse-sidebar"):
                with gr.Column(elem_id="vaniverse-upload"):
                    gr.HTML(
                        '<div class="vv-section-title">Documents</div>'
                        '<p class="vv-section-note">Upload a Telugu or English PDF. '
                        "Scanned pages are read automatically with OCR.</p>",
                        elem_classes=["vv-bare"],
                    )
                    upload = gr.File(
                        label="PDF file",
                        show_label=False,
                        file_types=[".pdf"],
                        type="filepath",
                        height=132,
                        elem_id="vaniverse-file",
                    )
                    ingest_button = gr.Button(
                        "Index PDF",
                        variant="primary",
                        elem_id="vaniverse-ingest-button",
                    )
                    with gr.Column(elem_id="vaniverse-status-card"):
                        ingest_status = gr.HTML(
                            value=_initial_progress_card(),
                            elem_id="vaniverse-ingest-status",
                        )
                        index_status = gr.Markdown(
                            value=_index_status_markdown(),
                            elem_id="vaniverse-index-status",
                        )

                with gr.Accordion(
                    "Use your own Groq key (BYOK)",
                    open=False,
                    elem_id="vaniverse-byok",
                ):
                    with gr.Column(elem_id="vaniverse-byok-body"):
                        gr.Markdown(
                            "Optional. The key stays in this browser session and is sent "
                            "only with your questions. Leave it empty to use the server "
                            "`GROQ_API_KEY`."
                        )
                        groq_key = gr.Textbox(
                            label="Groq API key",
                            type="password",
                            placeholder="gsk_…",
                            elem_id="vaniverse-groq-key",
                        )

                with gr.Column(elem_id="vaniverse-language"):
                    gr.HTML(
                        '<div class="vv-section-title">Voice language</div>',
                        elem_classes=["vv-bare"],
                    )
                    voice_language = gr.Radio(
                        choices=["Telugu", "English"],
                        value="Telugu",
                        label="Spoken language",
                        show_label=False,
                        container=False,
                        elem_id="vaniverse-voice-lang",
                    )

            with gr.Column(scale=7, min_width=0, elem_id="vaniverse-main"):
                with gr.Row(elem_id="vaniverse-toolbar"):
                    gr.HTML(
                        '<div class="vv-section-title">Conversation</div>',
                        elem_classes=["vv-bare"],
                    )
                    clear_button = gr.Button(
                        "Clear conversation",
                        variant="secondary",
                        size="sm",
                        scale=0,
                        min_width=0,
                        elem_classes=["vv-clear-btn"],
                    )

                chatbot = gr.Chatbot(
                    label="Reading Room",
                    show_label=False,
                    layout="bubble",
                    height=560,
                    container=False,
                    feedback_options=None,
                    placeholder=_welcome_markdown(),
                    elem_id="vaniverse-chat",
                )
                raw_history = gr.State(value=[])

                with gr.Row(elem_id="vaniverse-chip-row"):
                    for example_query in _EXAMPLE_QUERIES[:3]:
                        example_chip = gr.Button(
                            example_query,
                            variant="secondary",
                            size="sm",
                            scale=0,
                            min_width=0,
                            elem_classes=["example-chip"],
                        )
                        _starter_chips.append((example_chip, example_query))

                with gr.Row(elem_id="vaniverse-input-row"):
                    question = gr.Textbox(
                        show_label=False,
                        placeholder="Ask about your documents…",
                        lines=1,
                        max_lines=4,
                        scale=8,
                        min_width=0,
                        container=False,
                        elem_id="vaniverse-question",
                    )
                    ask_button = gr.Button(
                        "Ask",
                        variant="primary",
                        scale=1,
                        min_width=72,
                        elem_id="vaniverse-ask",
                    )

                with gr.Accordion(
                    "Ask by voice (tinyasr)",
                    open=False,
                    elem_id="vaniverse-voice",
                ):
                    with gr.Column(elem_id="vaniverse-voice-body"):
                        if _asr_available():
                            gr.Markdown(
                                "Record or upload a short clip. The transcript fills the "
                                "question box so you can edit it before asking. Choose the "
                                "spoken language in the sidebar."
                            )
                        else:
                            gr.Markdown(
                                "Voice input is available in the Linux Docker image "
                                "(`tinyasr`). On this machine, type the question instead."
                            )
                        voice_audio = gr.Audio(
                            sources=["microphone", "upload"],
                            type="filepath",
                            format="wav",
                            label="Voice question",
                            elem_id="vaniverse-voice-audio",
                        )
                        transcribe_button = gr.Button(
                            "Transcribe into the question box",
                            variant="secondary",
                            size="sm",
                            elem_id="vaniverse-transcribe-button",
                        )
                        voice_status = gr.Markdown(elem_id="vaniverse-voice-status")

        gr.HTML(_FOOTER_HTML, elem_id="vaniverse-footer")

        for example_chip, example_query in _starter_chips:
            example_chip.click(
                lambda value=example_query: value,
                inputs=None,
                outputs=question,
            )

        ask_button.click(
            respond,
            inputs=[question, chatbot, raw_history, groq_key],
            outputs=[question, chatbot, raw_history],
        )
        question.submit(
            respond,
            inputs=[question, chatbot, raw_history, groq_key],
            outputs=[question, chatbot, raw_history],
        )
        transcribe_button.click(
            transcribe_voice,
            inputs=[voice_audio, voice_language, question],
            outputs=[question, voice_status],
        )
        voice_audio.stop_recording(
            transcribe_voice,
            inputs=[voice_audio, voice_language, question],
            outputs=[question, voice_status],
        )
        voice_audio.upload(
            transcribe_voice,
            inputs=[voice_audio, voice_language, question],
            outputs=[question, voice_status],
        )
        clear_button.click(
            clear_chat,
            inputs=None,
            outputs=[chatbot, raw_history, question],
        )

        ingest_button.click(
            ingest_pdf_with_progress,
            inputs=[upload],
            outputs=[ingest_status, index_status, chatbot],
            show_progress="hidden",
            trigger_mode="once",
            concurrency_limit=1,
            concurrency_id="vaniverse-ingestion",
            stream_every=0.1,
            api_visibility="private",
        )
        upload.change(
            _select_pdf,
            inputs=[upload],
            outputs=[ingest_status],
            show_progress="hidden",
            api_visibility="private",
        )

        # Keep the original ingestion API and its Markdown response available.
        with gr.Column(visible=False):
            _api_ingest_button = gr.Button("Ingest PDF", visible=False)
            _api_ingest_status = gr.Markdown(visible=False)
            _api_index_status = gr.Markdown(visible=False)
        _api_ingest_button.click(
            ingest_pdf,
            inputs=[upload],
            outputs=[_api_ingest_status, _api_index_status],
            api_name="ingest_pdf",
        )


def _launch_server() -> tuple[str, int]:
    port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    host = os.getenv("HOST") or os.getenv("GRADIO_SERVER_NAME") or "127.0.0.1"
    if os.getenv("PORT") or os.getenv("GRADIO_SERVER_NAME"):
        host = os.getenv("HOST") or os.getenv("GRADIO_SERVER_NAME") or "0.0.0.0"
    return host, port


if __name__ == "__main__":
    host, port = _launch_server()
    demo.queue()
    demo.launch(
        server_name=host,
        server_port=port,
        theme=_THEME,
        css=_CSS,
        head=_HEAD,
    )
