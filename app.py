import spaces

# Gradio entrypoint for deploying VāṇiVerse on Hugging Face Spaces ZeroGPU.
# A thin "Reading Room" UI over the existing ingestion, retrieval, and reasoning
# modules. The FastAPI service, Streamlit UI, tests, and core logic are unchanged.
# `import spaces` must stay first so it runs before torch/gradio/VāṇiVerse imports.

import hashlib
import html
import traceback
from contextvars import ContextVar
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load a local .env when present, then apply Spaces-friendly defaults.
# Real environment variables (including Hugging Face Secrets) always win.
load_dotenv()

os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("GROQ_MODEL", "qwen/qwen3.8-27b")
os.environ.setdefault("VECTOR_BACKEND", "faiss")
os.environ.setdefault("HYBRID_ENABLED", "true")
os.environ.setdefault("SCORE_THRESHOLD_TELUGU", "0.41")
os.environ.setdefault("SCORE_THRESHOLD_ROMAN", "0.40")
os.environ.setdefault("OCR_DPI", "300")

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
from reasoning.generator import Generator, redact_api_key
from reasoning.prompter import build_no_result_prompt, build_prompt
from reasoning.verify import verify_answer
from retrieval.vector_store import VectorStore

logger = logging.getLogger("vaaniverse.app")

# ══════════════════════════════════════════════════════════════════════════════
# Shared state
# ══════════════════════════════════════════════════════════════════════════════

_INIT_LOCK = threading.Lock()
_STORE_LOCK = threading.RLock()
_store: VectorStore | None = None
_generator: Generator | None = None
_store_error: str | None = None

_EXAMPLE_QUERIES = [
    "నేను ఎవరు?",
    "eruka ante emiti?",
    "What is awareness?",
]

_SNIPPET_CHARS = 420
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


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
    return value.strip() if isinstance(value, str) else ""


def _redact_data(value: Any, key: str) -> Any:
    if not key:
        return value
    if isinstance(value, str):
        return redact_api_key(value, key)
    if isinstance(value, dict):
        return {
            _redact_data(k, key): _redact_data(v, key)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_data(item, key) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_data(item, key) for item in value)
    return value


_REQUEST_KEY: ContextVar[str] = ContextVar("vaaniverse_request_key", default="")
_PREVIOUS_LOG_FACTORY = logging.getLogRecordFactory()


def _redacting_log_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
    record = _PREVIOUS_LOG_FACTORY(*args, **kwargs)
    key = _REQUEST_KEY.get()
    if key:
        try:
            record.msg = redact_api_key(record.getMessage(), key)
            record.args = ()
            if record.exc_info:
                record.exc_text = redact_api_key(
                    logging.Formatter().formatException(record.exc_info), key
                )
                record.exc_info = None
            if record.exc_text:
                record.exc_text = redact_api_key(record.exc_text, key)
            if record.stack_info:
                record.stack_info = redact_api_key(record.stack_info, key)
        except Exception:
            record.msg = "Log message unavailable during a BYOK request."
            record.args = ()
            record.exc_info = None
            record.exc_text = None
    return record


logging.setLogRecordFactory(_redacting_log_factory)


def _provider_config_error(provider: str, groq_api_key: str | None = None) -> str | None:
    if provider == "groq" and _normalize_groq_key(groq_api_key):
        return None
    if provider == "groq" and not config.GROQ_CONFIGURED:
        return (
            "Groq is selected but `GROQ_API_KEY` is not configured. Add it as a "
            "Space secret (Settings -> Variables and secrets), or set "
            "`LLM_PROVIDER=ollama`."
        )
    return None


def _index_status_markdown() -> str:
    store = _get_store()
    total = store.total_vectors
    if total == 0:
        if _store_error:
            return (
                "**Index not loaded:** "
                f"{html.escape(_store_error)}. Upload a PDF below to rebuild it."
            )
        return "**Index empty.** Upload a PDF below to add it to the reading room."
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


@spaces.GPU(duration=60)
def _run_rag(
    question: str,
    raw_history: list[dict],
    groq_api_key: str | None = None,
) -> dict[str, Any]:
    """Run one request, keeping any user-supplied key scoped to that request."""
    key = _normalize_groq_key(groq_api_key)
    if not key:
        return _run_rag_request(question, raw_history)

    token = _REQUEST_KEY.set(key)
    started = time.perf_counter()
    try:
        result = _run_rag_request(question, raw_history, key)
        return _redact_data(result, key)
    except Exception as exc:
        logger.error(
            "BYOK request failed:\n%s",
            redact_api_key(traceback.format_exc(), key),
        )
        result = _base_result(script="unknown", threshold=0.0, provider="groq")
        result["answer"] = (
            "**Request failed:** "
            + html.escape(redact_api_key(exc, key))
        )
        return _finish(result, started)
    finally:
        _REQUEST_KEY.reset(token)


def _run_rag_request(
    question: str,
    raw_history: list[dict],
    byok_key: str = "",
) -> dict[str, Any]:
    """Retrieve, prompt, generate, and optionally verify citations."""
    started = time.perf_counter()
    script = detect_script(question)
    normalized_query = normalize(question, transliterate=True)
    threshold = config.threshold_for_script(script)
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
            "The reading room has no indexed passages yet. Upload a PDF in the "
            "sidebar and ingest a document first."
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
        if byok_key:
            logger.error("Retrieval failed:\n%s", redact_api_key(traceback.format_exc(), byok_key))
        else:
            logger.exception("Retrieval failed")
        result["answer"] = f"**Retrieval failed:** {html.escape(redact_api_key(exc, byok_key))}"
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
            response = generator.generate(
                prompt, provider="groq", groq_api_key=byok_key
            )
        else:
            response = generator.generate(prompt, provider=provider_name)
    except LLMInferenceError as exc:
        safe_error = redact_api_key(exc.message, byok_key)
        if byok_key:
            logger.warning("BYOK generation failed: %s", safe_error)
        result["answer"] = f"**LLM error:** {html.escape(safe_error)}"
        return _finish(result, started)
    except Exception as exc:
        if byok_key:
            logger.error("Generation failed:\n%s", redact_api_key(traceback.format_exc(), byok_key))
        else:
            logger.exception("Generation failed")
        result["answer"] = f"**Generation failed:** {html.escape(redact_api_key(exc, byok_key))}"
        return _finish(result, started)

    verification = None
    if chunks and config.CITATION_VERIFY_ENABLED:
        try:
            verification = verify_answer(
                response.answer, [chunk.text for chunk in chunks]
            ).to_dict()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Citation verification failed: %s",
                redact_api_key(exc, byok_key) if byok_key else exc,
            )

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

    pills: list[str] = []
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

        pills.append(
            f'<span class="vv-pill vv-citation" title="Relevance score {score:.2f}">'
            f"[{index}] {filename} &middot; p. {page}</span>"
        )
        rows.append(
            "<p>"
            f"<b>[SOURCE {index}]</b> {filename} &middot; page {page} "
            f"&middot; score {score:.2f}"
            f"<br/>{snippet_html}"
            "</p>"
        )

    return (
        '<div class="vv-pills vv-citations">' + "".join(pills) + "</div>\n"
        "<details>\n"
        f"<summary><b>Source excerpts ({len(sources)})</b></summary>\n"
        + "\n".join(rows)
        + "\n</details>"
    )


def _format_meta_line(result: dict[str, Any]) -> str:
    script = str(result.get("script") or "unknown")
    provider = str(result.get("provider") or "unknown")
    model = str(result.get("model") or "unknown")
    chunks = int(result.get("chunks_count") or 0)
    latency_ms = float(result.get("latency_ms") or 0.0)

    parts = [
        f"Chunks retrieved: {chunks}",
        f"Script: {script}",
        f"Model: {provider}/{model}",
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

    return (
        '<div class="vv-pills vv-meta">'
        + "".join(f'<span class="vv-pill">{html.escape(part)}</span>' for part in parts)
        + "</div>"
    )


def _format_assistant_message(result: dict[str, Any]) -> str:
    parts = [str(result.get("answer") or "No answer generated.").strip()]
    parts.append(_format_meta_line(result))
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

    key = _normalize_groq_key(groq_api_key)
    if key:
        token = _REQUEST_KEY.set(key)
        try:
            result = _redact_data(
                _run_rag(message, raw_history, groq_api_key=key), key
            )
        except Exception as exc:
            safe_error = redact_api_key(exc, key)
            logger.error("BYOK request failed: %s", safe_error)
            result = _base_result(script="unknown", threshold=0.0, provider="groq")
            result["answer"] = f"**Request failed:** {html.escape(safe_error)}"
        finally:
            _REQUEST_KEY.reset(token)
        message = redact_api_key(message, key)
    else:
        result = _run_rag(message, raw_history)

    display_history.append({"role": "user", "content": message})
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
    return f"**Ingestion failed:** {html.escape(message)}", ""


@spaces.GPU(duration=120)
def _ingest_pdf_on_gpu(file_path: str) -> tuple[bool, str]:
    """Parse, chunk, embed, and index one PDF inside a ZeroGPU allocation.

    ``file_path`` is a plain string so only picklable data crosses the fork
    boundary. Returns ``(succeeded, status_or_error_message)``.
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
    """Gradio handler: normalize the upload to a plain path, then run on GPU."""
    if not file_obj:
        return _ingest_failure("Choose a PDF file first.")

    if isinstance(file_obj, (str, Path)):
        file_path = str(file_obj)
    else:
        file_path = str(getattr(file_obj, "name", "") or "")
    if not file_path:
        return _ingest_failure("Choose a PDF file first.")

    try:
        ok, message = _ingest_pdf_on_gpu(file_path)
    except Exception as exc:
        logger.exception("PDF ingestion failed")
        return _ingest_failure(str(exc) or "The PDF could not be indexed.")
    if not ok:
        return _ingest_failure(message)

    # The GPU function runs in a forked ZeroGPU worker, so reload the
    # persisted index into this process for later queries and status labels.
    try:
        store = _get_store()
        with _STORE_LOCK:
            store.load()
            store._bm25 = None
        return message, _index_status_markdown()
    except Exception as exc:
        logger.exception("Failed to reload index after ingestion")
        return (
            f"{message} (Index reload warning: {html.escape(str(exc))})",
            "",
        )


def ingest_pdf_with_progress(file_obj: Any):
    yield "**Indexing PDF…**", ""
    try:
        yield ingest_pdf(file_obj)
    except Exception as exc:
        logger.exception("PDF ingestion failed")
        yield _ingest_failure(str(exc) or "The PDF could not be indexed.")


def reset_upload_status(file_obj: Any) -> tuple[str, str]:
    if file_obj:
        return "PDF selected. Click **Ingest PDF** to index it.", ""
    return "", ""


# ══════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ══════════════════════════════════════════════════════════════════════════════

_ACTIVE_PROVIDER = _provider_name()

_HEAD = """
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
    button_secondary_background_fill_hover="#f4f1ea",
    button_secondary_background_fill_hover_dark="#f4f1ea",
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

_CSS = """
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Telugu:wght@400;500;600;700&display=swap");

:root {
  color-scheme: light;
  --vv-paper: #faf8f5;
  --vv-card: #ffffff;
  --vv-hairline: #e6e0d6;
  --vv-ink: #1f1d1a;
  --vv-muted: #6b655e;
  --vv-accent: #c25934;
  --vv-accent-hover: #a94b2b;
  --vv-accent-soft: #f6e9e2;
}

html, body, gradio-app {
  background: var(--vv-paper) !important;
  color: var(--vv-ink) !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

.gradio-container {
  color-scheme: light;
  max-width: none !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
}

/* Keep inline code and file previews readable in OS dark mode */
code,
.prose code,
.md code {
  background: #f0ede6 !important;
  color: #1f1d1a !important;
  border: 1px solid #e6e0d6 !important;
  padding: 1px 5px;
  border-radius: 4px;
}

.file-preview,
.file-preview table,
.file-preview tr,
.file-preview td,
.file-preview th,
.file-preview .filename,
.file-preview .file-size {
  background: #f5f3ee !important;
  color: #1f1d1a !important;
  border-color: #e6e0d6 !important;
}

footer {
  display: none !important;
}

#vaniverse-shell {
  max-width: 900px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 30px 20px 56px !important;
  gap: 12px !important;
  background: transparent !important;
}

/* Compact typographic header */
#vaniverse-header {
  padding: 0 2px 4px !important;
}

.vv-header {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 6px 14px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--vv-hairline);
}

.vv-title {
  margin: 0;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif;
  font-size: 28px;
  line-height: 1.15;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: var(--vv-ink);
}

.vv-subtitle {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.5;
  font-weight: 400;
  color: var(--vv-muted);
}

/* Index status toolbar and setup notices */
#vaniverse-toolbar {
  align-items: center !important;
  gap: 12px !important;
  margin: -2px 0 2px !important;
  padding: 0 2px !important;
  min-height: 0 !important;
}

#vaniverse-index-status {
  padding: 0 !important;
  margin: 0 !important;
}

#vaniverse-index-status p {
  margin: 0 !important;
  font-size: 12.5px !important;
  line-height: 1.5 !important;
  color: var(--vv-muted) !important;
}

#vaniverse-index-status strong {
  color: var(--vv-ink) !important;
  font-weight: 600 !important;
}

#vaniverse-index-status code {
  background: #f1eee7 !important;
  border-radius: 5px !important;
  padding: 1px 5px !important;
  font-size: 12px !important;
  color: #4a463f !important;
}

.vv-notice {
  margin: 0 2px 2px !important;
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

/* Chat / answer card */
#vaniverse-chat {
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 18px !important;
  box-shadow: none !important;
  padding: 8px 0 !important;
  overflow: hidden !important;
}

#vaniverse-chat > div {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

#vaniverse-chat .message-wrap {
  background: transparent !important;
  padding: 0 16px !important;
}

#vaniverse-chat .message-row {
  margin: 9px 0 !important;
}

/* Remove Gradio's inner message card so each turn renders as one clean bubble */
#vaniverse-chat .message-row.bubble .message {
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  border-radius: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}

/* Keep only subtle per-message copy actions, not the extra top toolbar */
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
  max-width: 92% !important;
  padding: 11px 14px !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 16px !important;
  box-shadow: none !important;
}

#vaniverse-chat .message-row.user-row {
  align-self: flex-end !important;
  background: var(--vv-accent-soft) !important;
  border-color: #ecd7cc !important;
  border-bottom-right-radius: 5px !important;
}

#vaniverse-chat .message-row.user-row .prose,
#vaniverse-chat .message-row.user-row .prose p {
  color: #3d2418 !important;
}

#vaniverse-chat .message-row.bot-row {
  align-self: flex-start !important;
  background: #fbfaf7 !important;
  border-color: var(--vv-hairline) !important;
  border-bottom-left-radius: 5px !important;
}

#vaniverse-chat .prose {
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 15px !important;
  line-height: 1.68 !important;
  color: var(--vv-ink) !important;
}

#vaniverse-chat .prose p {
  margin: 0 0 8px !important;
}

#vaniverse-chat .prose p:last-child {
  margin-bottom: 0 !important;
}

/* Compact muted metadata strip below assistant responses */
#vaniverse-chat .message-row.bot-row .prose p:has(> em:only-child) {
  margin: 11px 0 2px !important;
  padding-top: 8px !important;
  border-top: 1px solid var(--vv-hairline) !important;
}

#vaniverse-chat .message-row.bot-row .prose p > em:only-child {
  display: block;
  font-style: normal !important;
  font-size: 11.5px !important;
  line-height: 1.5 !important;
  letter-spacing: 0.005em;
  color: var(--vv-muted) !important;
}

#vaniverse-chat details {
  margin: 9px 0 0 !important;
  font-size: 12.5px !important;
  color: var(--vv-muted) !important;
}

#vaniverse-chat details summary {
  cursor: pointer;
  color: var(--vv-accent) !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  letter-spacing: 0.015em;
  outline: none;
}

#vaniverse-chat details[open] summary {
  margin-bottom: 6px;
}

#vaniverse-chat details p {
  margin: 7px 0 !important;
  font-size: 12.5px !important;
  line-height: 1.55 !important;
  color: var(--vv-muted) !important;
}

#vaniverse-chat details b {
  color: var(--vv-ink) !important;
  font-weight: 600 !important;
}

/* Compact inline question + Ask row */
#vaniverse-input-row {
  gap: 10px !important;
  align-items: stretch !important;
  flex-wrap: nowrap !important;
  margin-top: 2px !important;
}

#vaniverse-question {
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
  padding: 0 !important;
  overflow: hidden !important;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

#vaniverse-question:focus-within {
  border-color: var(--vv-accent) !important;
  box-shadow: 0 0 0 3px rgba(194, 89, 52, 0.14) !important;
}

#vaniverse-question textarea,
#vaniverse-question input {
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 15px !important;
  line-height: 1.5 !important;
  padding: 13px 16px !important;
  background: transparent !important;
  color: var(--vv-ink) !important;
  border: none !important;
  box-shadow: none !important;
  resize: none !important;
}

#vaniverse-question textarea::placeholder,
#vaniverse-question input::placeholder {
  color: #6b655e !important;
}

#vaniverse-ask,
#vaniverse-ask button {
  min-width: 96px !important;
  width: 96px !important;
  height: 50px !important;
  padding: 0 20px !important;
  border-radius: 14px !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em;
  box-shadow: none !important;
}

#vaniverse-ask {
  flex: 0 0 96px !important;
}

#vaniverse-ask button {
  height: 100% !important;
}

/* Example query pill chips + clear action */
#vaniverse-chip-row {
  gap: 8px !important;
  flex-wrap: wrap !important;
  align-items: center !important;
  margin-top: 0 !important;
  padding: 0 2px !important;
  min-height: 0 !important;
}

.example-chip {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.example-chip button,
button.example-chip {
  width: auto !important;
  border-radius: 999px !important;
  padding: 6px 13px !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  line-height: 1.35 !important;
  color: var(--vv-muted) !important;
  background: rgba(31, 29, 26, 0.035) !important;
  border: 1px solid var(--vv-hairline) !important;
  box-shadow: none !important;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}

.example-chip button:hover,
button.example-chip:hover {
  color: var(--vv-accent) !important;
  background: var(--vv-accent-soft) !important;
  border-color: #e3c3b4 !important;
}

.vv-clear-btn {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  margin-left: auto !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.vv-clear-btn button,
button.vv-clear-btn {
  width: auto !important;
  border: none !important;
  border-radius: 999px !important;
  padding: 6px 8px !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  color: var(--vv-muted) !important;
  background: transparent !important;
  box-shadow: none !important;
}

.vv-clear-btn button:hover,
button.vv-clear-btn:hover {
  color: var(--vv-accent) !important;
  background: transparent !important;
}

/* Collapsible PDF upload */
#vaniverse-upload {
  margin-top: 8px !important;
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
  overflow: hidden !important;
}

#vaniverse-upload .label-wrap {
  padding: 13px 16px !important;
  color: var(--vv-muted) !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}

#vaniverse-upload .label-wrap:hover {
  color: var(--vv-ink) !important;
}

#vaniverse-upload .label-wrap.open {
  margin-bottom: 0 !important;
  border-bottom: 1px solid var(--vv-hairline) !important;
}

#vaniverse-upload-body {
  padding: 14px 16px 16px !important;
  gap: 10px !important;
  background: transparent !important;
}

#vaniverse-upload-body p {
  margin: 0 !important;
  font-size: 13px !important;
  line-height: 1.6 !important;
  color: var(--vv-muted) !important;
}

#vaniverse-file {
  background: #fcfbf8 !important;
  border: 1px dashed #d8d3c9 !important;
  border-radius: 12px !important;
  box-shadow: none !important;
}

#vaniverse-file .wrap,
#vaniverse-file .file-wrap {
  font-size: 13px !important;
}

#vaniverse-ingest-button,
#vaniverse-ingest-button button {
  width: fit-content !important;
  flex: 0 0 auto !important;
  align-self: flex-start !important;
  border-radius: 10px !important;
  padding: 8px 16px !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  color: var(--vv-ink) !important;
  background: #ffffff !important;
  border: 1px solid var(--vv-hairline) !important;
  box-shadow: none !important;
}

#vaniverse-ingest-button:hover,
#vaniverse-ingest-button button:hover {
  background: #f4f1ea !important;
}

#vaniverse-ingest-status p {
  margin: 0 !important;
  font-size: 12.5px !important;
  line-height: 1.55 !important;
  color: var(--vv-muted) !important;
}

@media (max-width: 640px) {
  #vaniverse-shell {
    padding: 20px 14px 40px !important;
  }

  .vv-title {
    font-size: 24px;
  }

  #vaniverse-chat {
    border-radius: 14px !important;
  }

  #vaniverse-chat .message-wrap {
    padding: 0 10px !important;
  }

  #vaniverse-chat .message-row.bubble {
    max-width: 96% !important;
  }

  #vaniverse-ask,
  #vaniverse-ask button {
    width: 82px !important;
    min-width: 82px !important;
  }

  #vaniverse-ask {
    flex-basis: 82px !important;
  }
}

/* Warm paper palette, locked to light mode */
:root, :root.dark, html, body, body.dark, .dark, .gradio-container, .gradio-container.dark {
  color-scheme: light !important;
  --vv-paper: #faf8f5;
  --vv-card: #ffffff;
  --vv-hairline: #e6e0d6;
  --vv-ink: #1f1d1a;
  --vv-muted: #6b655e;
  --vv-accent: #c25934;
  --body-background-fill: #faf8f5 !important;
  --body-text-color: #1f1d1a !important;
  --body-text-color-subdued: #6b655e !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #faf8f5 !important;
  --border-color-primary: #e6e0d6 !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e6e0d6 !important;
  --block-label-background-fill: #ffffff !important;
  --block-label-text-color: #6b655e !important;
  --block-title-text-color: #1f1d1a !important;
  --block-info-text-color: #6b655e !important;
  --input-background-fill: #ffffff !important;
  --input-background-fill-focus: #ffffff !important;
  --input-border-color: #e6e0d6 !important;
  --input-placeholder-color: #6b655e !important;
  --table-even-background-fill: #ffffff !important;
  --table-odd-background-fill: #faf8f5 !important;
  --table-row-focus: #f6e9e2 !important;
  --code-background-fill: #f3efe8 !important;
  --accordion-text-color: #1f1d1a !important;
  --checkbox-label-background-fill: #ffffff !important;
  --checkbox-label-text-color: #1f1d1a !important;
}

.gradio-container, .gradio-container button, .gradio-container input,
.gradio-container textarea, .gradio-container select, .gradio-container .prose {
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
}

.gradio-container .prose,
.gradio-container .prose :is(p, li, blockquote, h1, h2, h3, h4, td, th),
.gradio-container .message,
.gradio-container .message-row,
.gradio-container textarea,
.gradio-container input,
.gradio-container select,
.gradio-container .vv-pill,
.gradio-container button.example-chip {
  line-height: 1.65 !important;
}

.gradio-container :is(input:not([type="file"]):not([type="checkbox"]):not([type="radio"]), textarea, select),
.gradio-container [role="combobox"],
.gradio-container [role="listbox"],
.gradio-container [role="option"],
.gradio-container ul.options,
.gradio-container ul.options li,
.gradio-container .dropdown-arrow,
.gradio-container .secondary-wrap {
  background-color: #ffffff !important;
  color: #1f1d1a !important;
  border-color: #e6e0d6 !important;
  color-scheme: light !important;
}

.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"],
.gradio-container ul.options li:hover,
.gradio-container ul.options li.selected {
  background-color: #f6e9e2 !important;
  color: #1f1d1a !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: #6b655e !important;
  opacity: 1 !important;
}

.gradio-container code:not(pre code),
.gradio-container .prose code:not(pre code) {
  display: inline !important;
  margin: 0 !important;
}

.gradio-container code,
.gradio-container .prose code {
  background: #f3efe8 !important;
  color: #1f1d1a !important;
  border: 1px solid #e6e0d6 !important;
  overflow-wrap: anywhere;
}

#vaniverse-file,
#vaniverse-file .wrap,
#vaniverse-file .file-wrap,
#vaniverse-file .upload-container,
#vaniverse-file .file-preview,
#vaniverse-file .file-preview *,
.gradio-container .file-preview,
.gradio-container .file-preview :is(table, tbody, tr, td, th, a, span, div) {
  background-color: #ffffff !important;
  color: #1f1d1a !important;
  border-color: #e6e0d6 !important;
}

#vaniverse-file {
  border: 1px dashed #d8cfc2 !important;
}
#vaniverse-file svg {
  color: #6b655e !important;
}

/* Two-column reading room */
#vaniverse-shell {
  max-width: 1280px !important;
  padding: 20px 24px 20px !important;
  gap: 16px !important;
}

#vaniverse-header, #vaniverse-footer, #vaniverse-chat-heading,
#vaniverse-header .html-container, #vaniverse-footer .html-container,
#vaniverse-chat-heading .html-container,
#vaniverse-status-card .html-container {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  box-shadow: none !important;
}

.vv-header {
  align-items: center;
  gap: 6px 14px;
  padding-bottom: 14px;
}
.vv-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 30px;
  line-height: 1.3;
}
.vv-engine {
  margin-left: auto;
  padding: 4px 11px;
  border: 1px solid var(--vv-hairline);
  border-radius: 999px;
  background: var(--vv-card);
  color: var(--vv-muted);
  font-size: 12px;
  line-height: 1.5;
  white-space: nowrap;
}

#vaniverse-layout {
  display: grid !important;
  grid-template-columns: minmax(0, 30fr) minmax(0, 70fr) !important;
  gap: 20px !important;
  align-items: start !important;
}
#vaniverse-sidebar, #vaniverse-workspace {
  width: 100% !important;
  min-width: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  gap: 12px !important;
}

#vaniverse-upload {
  margin: 0 !important;
  padding: 16px !important;
  gap: 10px !important;
}
#vaniverse-upload p {
  margin: 0;
  font-size: 13px;
  color: var(--vv-muted);
}
#vaniverse-upload h3 {
  margin: 0;
  font-size: 16px;
  color: var(--vv-ink);
}
#vaniverse-ingest-button,
#vaniverse-ingest-button button {
  width: 100% !important;
  align-self: stretch !important;
}

#vaniverse-status-card {
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 14px !important;
  padding: 14px 16px !important;
  gap: 8px !important;
  overflow-wrap: anywhere;
}
#vaniverse-status-card .vv-section-label {
  margin: 0;
  color: var(--vv-muted);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: .08em;
  text-transform: uppercase;
}
#vaniverse-index-status,
#vaniverse-ingest-status {
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
}
#vaniverse-index-status:not(:has(p)),
#vaniverse-ingest-status:not(:has(p)) {
  display: none !important;
}
#vaniverse-index-status p,
#vaniverse-ingest-status p {
  font-size: 13px !important;
  line-height: 1.65 !important;
  overflow-wrap: anywhere;
}

#vaniverse-byok {
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 14px !important;
  overflow: hidden !important;
}
#vaniverse-byok .label-wrap {
  display: flex !important;
  justify-content: space-between !important;
  align-items: center !important;
  width: 100% !important;
  gap: 8px !important;
  text-align: left !important;
  color: var(--vv-ink) !important;
  background: var(--vv-card) !important;
}
#vaniverse-byok .form,
#vaniverse-byok-key {
  border: none !important;
  box-shadow: none !important;
  background: var(--vv-card) !important;
}

#vaniverse-byok-key {
  padding: 4px 12px 12px !important;
}

#vaniverse-byok-key .info-text {
  line-height: 1.65 !important;
  color: var(--vv-muted) !important;
}

#vaniverse-toolbar {
  margin: 0 !important;
  justify-content: space-between !important;
  min-height: 30px !important;
}
.vv-workspace-title {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  color: var(--vv-ink);
}

#vaniverse-chat {
  height: 560px !important;
  background: var(--vv-card) !important;
  color: var(--vv-ink) !important;
}
#vaniverse-chat .placeholder,
#vaniverse-chat .placeholder * {
  color: var(--vv-muted) !important;
  line-height: 1.65 !important;
}
#vaniverse-chat .message-row.bot-row {
  width: 94% !important;
  max-width: 94% !important;
  background: #ffffff !important;
}
#vaniverse-chat .message,
#vaniverse-chat .message-row {
  overflow-wrap: anywhere;
}

#vaniverse-chat .vv-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 10px 0 0;
}
#vaniverse-chat .vv-meta {
  padding-top: 10px;
  border-top: 1px solid var(--vv-hairline);
}
#vaniverse-chat .vv-pill {
  display: inline-block;
  max-width: 100%;
  padding: 2px 9px;
  border: 1px solid var(--vv-hairline);
  border-radius: 999px;
  background: var(--vv-paper);
  color: var(--vv-muted);
  font-size: 11.5px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}
#vaniverse-chat .vv-citation {
  background: #fbf0ea;
  border-color: #efd9ce;
  color: #934326;
}
#vaniverse-chat details p {
  line-height: 1.65 !important;
}

#vaniverse-question {
  min-width: 0 !important;
}
#vaniverse-question textarea,
#vaniverse-question input {
  background: #ffffff !important;
  color: #1f1d1a !important;
  line-height: 1.65 !important;
}

.vv-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-top: 12px;
  border-top: 1px solid var(--vv-hairline);
  color: var(--vv-muted);
  font-size: 12px;
  line-height: 1.5;
  white-space: nowrap;
}
.vv-footer a {
  color: #a94b2b !important;
  text-decoration: none;
}
.vv-footer a:hover {
  text-decoration: underline;
}

@media (max-width: 900px) {
  #vaniverse-shell {
    width: calc(100% + 40px) !important;
    margin-left: -20px !important;
    margin-right: -20px !important;
    padding: 14px 12px !important;
  }
  #vaniverse-layout {
    grid-template-columns: minmax(0, 1fr) !important;
    gap: 16px !important;
  }
  .vv-engine {
    margin-left: 0;
  }
  #vaniverse-chat {
    height: 440px !important;
  }
  #vaniverse-question {
    min-width: 0 !important;
    flex: 1 1 0 !important;
  }
  .vv-footer, .vv-footer a, .vv-footer span {
    gap: 8px;
    font-size: 10.5px !important;
  }
}
"""

_HEADER_HTML = """
<header class="vv-header">
  <h1 class="vv-title">VāṇiVerse</h1>
  <p class="vv-subtitle">Telugu &amp; English PDF RAG</p>
  <span class="vv-engine">ZeroGPU • BGE-M3 + Groq</span>
</header>
"""

_FOOTER_HTML = """
<div class="vv-footer">
  <a href="https://github.com/sohansourab/vaaniVerse" target="_blank" rel="noopener noreferrer">VāṇiVerse on GitHub</a>
  <span>BYOK keys are used per request only.</span>
</div>
"""

_HEAD += """
<meta name="color-scheme" content="light">
<script>
(() => {
  const forceLight = () => {
    for (const el of [document.documentElement, document.body, ...document.querySelectorAll('.gradio-container.dark')]) {
      if (el && el.classList.contains('dark')) el.classList.remove('dark');
    }
    document.documentElement.style.colorScheme = 'light';
  };
  forceLight();
  new MutationObserver(forceLight).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['class'],
    subtree: true
  });
})();
</script>
"""

with gr.Blocks(title="VāṇiVerse — Reading Room") as demo:
    with gr.Column(elem_id="vaniverse-shell"):
        gr.HTML(_HEADER_HTML, elem_id="vaniverse-header")

        _setup_error = _provider_config_error(_ACTIVE_PROVIDER)
        if _setup_error:
            gr.Markdown(
                f"**Setup needed:** {_setup_error} You can also use your own Groq key.",
                elem_classes=["vv-notice"],
            )

        with gr.Row(elem_id="vaniverse-layout"):
            with gr.Column(scale=3, min_width=0, elem_id="vaniverse-sidebar"):
                with gr.Column(elem_id="vaniverse-upload"):
                    gr.Markdown(
                        "### Add a PDF\n\n"
                        "Upload a text or scanned PDF. Scanned pages are read "
                        "automatically with OCR."
                    )
                    upload = gr.File(
                        label="PDF file",
                        file_types=[".pdf"],
                        type="filepath",
                        height=160,
                        elem_id="vaniverse-file",
                    )
                    ingest_button = gr.Button(
                        "Ingest PDF",
                        variant="secondary",
                        elem_id="vaniverse-ingest-button",
                    )

                with gr.Column(elem_id="vaniverse-status-card"):
                    gr.HTML('<p class="vv-section-label">Indexing status</p>')
                    index_status = gr.Markdown(
                        value=_index_status_markdown(),
                        elem_id="vaniverse-index-status",
                    )
                    ingest_status = gr.Markdown(elem_id="vaniverse-ingest-status")

                with gr.Accordion(
                    "Use your own Groq key (BYOK)",
                    open=False,
                    elem_id="vaniverse-byok",
                ):
                    byok_key = gr.Textbox(
                        label="Groq API key",
                        type="password",
                        placeholder="gsk_...",
                        info=(
                            "Your key is used per request only and is not saved. "
                            "Leave blank to use the server key."
                        ),
                        value="",
                        buttons=[],
                        html_attributes={"autocomplete": "off"},
                        elem_id="vaniverse-byok-key",
                    )

            with gr.Column(scale=7, min_width=0, elem_id="vaniverse-workspace"):
                with gr.Row(elem_id="vaniverse-toolbar"):
                    gr.HTML(
                        '<p class="vv-workspace-title">Reading room</p>',
                        elem_id="vaniverse-chat-heading",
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
                    placeholder=(
                        "**Welcome to VāṇiVerse**\n\n"
                        "Ask a question about your documents in Telugu, Tenglish, "
                        "or English. Upload a PDF or choose a starter question below."
                    ),
                    elem_id="vaniverse-chat",
                )
                raw_history = gr.State(value=[])

                with gr.Row(elem_id="vaniverse-chip-row"):
                    starter_chips = []
                    for language, example_query in zip(
                        ("తెలుగు", "Tenglish", "English"), _EXAMPLE_QUERIES
                    ):
                        starter_chips.append(
                            (
                                gr.Button(
                                    f"{language}: {example_query}",
                                    variant="secondary",
                                    size="sm",
                                    scale=0,
                                    min_width=0,
                                    elem_classes=["example-chip"],
                                ),
                                example_query,
                            )
                        )

                with gr.Row(elem_id="vaniverse-input-row"):
                    question = gr.Textbox(
                        show_label=False,
                        placeholder="Ask in Telugu, Tenglish, or English...",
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
                        min_width=96,
                        elem_id="vaniverse-ask",
                    )

                for example_chip, example_query in starter_chips:
                    example_chip.click(
                        lambda value=example_query: value,
                        inputs=None,
                        outputs=question,
                        api_visibility="private",
                    )

        gr.HTML(_FOOTER_HTML, elem_id="vaniverse-footer")

        ask_button.click(
            respond,
            inputs=[question, chatbot, raw_history, byok_key],
            outputs=[question, chatbot, raw_history],
        )
        question.submit(
            respond,
            inputs=[question, chatbot, raw_history, byok_key],
            outputs=[question, chatbot, raw_history],
        )
        clear_button.click(
            clear_chat,
            inputs=None,
            outputs=[chatbot, raw_history, question],
        )
        upload.change(
            reset_upload_status,
            inputs=[upload],
            outputs=[ingest_status, index_status],
            show_progress="hidden",
        )
        ingest_button.click(
            ingest_pdf_with_progress,
            inputs=[upload],
            outputs=[ingest_status, index_status],
            show_progress="hidden",
        )


if __name__ == "__main__":
    demo.launch(theme=_THEME, css=_CSS, head=_HEAD)
