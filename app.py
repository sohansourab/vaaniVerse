# Gradio entrypoint for a CPU-only VāṇiVerse deployment (Azure Container Apps).
# A thin "Reading Room" UI over the existing ingestion, retrieval, and reasoning
# modules. The FastAPI service, Streamlit UI, tests, and core logic are unchanged.

import hashlib
import html
import logging
import os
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
            "The reading room has no indexed passages yet. Open "
            "**Add a PDF to the reading room** below and ingest a document first."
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
            "<p>"
            f"<b>[SOURCE {index}]</b> {filename} &middot; page {page} "
            f"&middot; score {score:.2f}"
            f"<br/>{snippet_html}"
            "</p>"
        )

    return (
        "<details>\n"
        f"<summary><b>Sources ({len(sources)})</b></summary>\n"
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
    body_background_fill="#faf9f6",
    body_background_fill_dark="#faf9f6",
    body_text_color="#1f1e1b",
    body_text_color_dark="#1f1e1b",
    body_text_color_subdued="#6f6a61",
    body_text_color_subdued_dark="#6f6a61",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#ffffff",
    background_fill_secondary="#faf9f6",
    background_fill_secondary_dark="#faf9f6",
    border_color_primary="#e6e3dc",
    border_color_primary_dark="#e6e3dc",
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
    block_border_color="#e6e3dc",
    block_border_color_dark="#e6e3dc",
    block_border_width="1px",
    block_shadow="none",
    block_shadow_dark="none",
    block_radius="16px",
    block_padding="16px",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="#6f6a61",
    block_label_text_color_dark="#6f6a61",
    block_label_border_width="0",
    block_label_border_width_dark="0",
    block_label_shadow="none",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_background_fill_focus="#ffffff",
    input_background_fill_focus_dark="#ffffff",
    input_border_color="#e6e3dc",
    input_border_color_dark="#e6e3dc",
    input_border_color_focus="#c25934",
    input_border_color_focus_dark="#c25934",
    input_border_width="1px",
    input_radius="12px",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(194, 89, 52, 0.14)",
    input_placeholder_color="#9a948a",
    input_placeholder_color_dark="#9a948a",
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
    button_secondary_border_color="#e6e3dc",
    button_secondary_border_color_dark="#e6e3dc",
    button_secondary_text_color="#1f1e1b",
    button_secondary_text_color_dark="#1f1e1b",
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
    accordion_text_color="#1f1e1b",
    accordion_text_color_dark="#1f1e1b",
    code_background_fill="#f0ede6",
    code_background_fill_dark="#f0ede6",
    table_text_color="#1f1e1b",
    table_text_color_dark="#1f1e1b",
    table_border_color="#e6e3dc",
    table_border_color_dark="#e6e3dc",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#ffffff",
    table_odd_background_fill="#f5f3ee",
    table_odd_background_fill_dark="#f5f3ee",
    table_row_focus="#f6e9e2",
    table_row_focus_dark="#f6e9e2",
    checkbox_background_color="#ffffff",
    checkbox_background_color_dark="#ffffff",
    checkbox_border_color="#e6e3dc",
    checkbox_border_color_dark="#e6e3dc",
    checkbox_label_background_fill="#ffffff",
    checkbox_label_background_fill_dark="#ffffff",
    checkbox_label_text_color="#1f1e1b",
    checkbox_label_text_color_dark="#1f1e1b",
    shadow_drop="none",
    shadow_drop_lg="none",
    shadow_inset="none",
    shadow_spread="0",
    panel_background_fill="#ffffff",
    panel_background_fill_dark="#ffffff",
    panel_border_color="#e6e3dc",
    panel_border_color_dark="#e6e3dc",
    container_radius="18px",
)

_CSS = """
:root,
.dark,
.gradio-container,
.gradio-container.dark {
  color-scheme: light !important;
  --vv-paper: #faf9f6;
  --vv-card: #ffffff;
  --vv-hairline: #e6e3dc;
  --vv-ink: #1f1e1b;
  --vv-muted: #6f6a61;
  --vv-accent: #c25934;
  --vv-accent-hover: #a94b2b;
  --vv-accent-soft: #f6e9e2;
  --code-background-fill: #f0ede6 !important;
  --table-odd-background-fill: #f5f3ee !important;
  --table-even-background-fill: #ffffff !important;
  --table-text-color: #1f1e1b !important;
  --table-border-color: #e6e3dc !important;
  --body-background-fill: #faf9f6 !important;
  --body-text-color: #1f1e1b !important;
  --block-background-fill: #ffffff !important;
  --input-background-fill: #ffffff !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #faf9f6 !important;
}

html, body, gradio-app {
  background: var(--vv-paper) !important;
  color: var(--vv-ink) !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
  color-scheme: light !important;
}

.gradio-container {
  color-scheme: light !important;
  max-width: none !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
}

/* Keep inline code and file previews readable when the OS is in dark mode.
   Gradio's dark tokens otherwise paint Markdown <code> and File rows near-black. */
code,
.prose code,
.md code,
.md :not(pre) > code,
.prose :not(pre) > code,
#vaniverse-index-status code,
#vaniverse-ingest-status code,
.dark code,
.dark .md code,
.dark .prose code,
.dark .md :not(pre) > code {
  background: #f0ede6 !important;
  background-color: #f0ede6 !important;
  color: #1f1e1b !important;
  border: 1px solid #e6e3dc !important;
  padding: 1px 5px;
  border-radius: 4px;
}

.file-preview,
.file-preview-holder,
.file-preview table,
.file-preview tbody,
.file-preview tr,
.file-preview td,
.file-preview th,
.file-preview .filename,
.file-preview .file-size,
table.file-preview,
table.file-preview tbody tr,
table.file-preview tbody tr:nth-child(odd),
table.file-preview tbody tr:nth-child(2n),
.dark .file-preview,
.dark .file-preview-holder,
.dark .file-preview table,
.dark table.file-preview tbody tr,
.dark table.file-preview tbody tr:nth-child(odd),
.dark table.file-preview tbody tr:nth-child(2n),
#vaniverse-file .file-preview,
#vaniverse-file table.file-preview tbody tr {
  background: #f5f3ee !important;
  background-color: #f5f3ee !important;
  color: #1f1e1b !important;
  border-color: #e6e3dc !important;
}

@media (prefers-color-scheme: dark) {
  html, body, gradio-app, .gradio-container {
    background: #faf9f6 !important;
    color: #1f1e1b !important;
    color-scheme: light !important;
  }

  code,
  .md code,
  .md :not(pre) > code,
  .prose code,
  #vaniverse-ingest-status code,
  #vaniverse-index-status code {
    background: #f0ede6 !important;
    color: #1f1e1b !important;
  }

  table.file-preview tbody tr,
  table.file-preview tbody tr:nth-child(odd),
  table.file-preview tbody tr:nth-child(2n),
  .file-preview,
  .file-preview-holder {
    background: #f5f3ee !important;
    color: #1f1e1b !important;
  }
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
  color: #9a948a !important;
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
  background: rgba(31, 30, 27, 0.035) !important;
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

/* Optional BYOK + voice */
#vaniverse-byok,
#vaniverse-voice {
  margin-top: 4px !important;
  background: var(--vv-card) !important;
  border: 1px solid var(--vv-hairline) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
  overflow: hidden !important;
}

#vaniverse-byok .label-wrap,
#vaniverse-voice .label-wrap {
  padding: 13px 16px !important;
  color: var(--vv-muted) !important;
  font-family: "Inter", "Noto Sans Telugu", ui-sans-serif, system-ui, sans-serif !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}

#vaniverse-byok-body,
#vaniverse-voice-body {
  padding: 14px 16px 16px !important;
  gap: 10px !important;
  background: transparent !important;
}

#vaniverse-byok-body p,
#vaniverse-voice-body p,
#vaniverse-voice-status p {
  margin: 0 !important;
  font-size: 12.5px !important;
  line-height: 1.55 !important;
  color: var(--vv-muted) !important;
}

#vaniverse-groq-key input,
#vaniverse-voice audio {
  background: #ffffff !important;
  color: #1f1e1b !important;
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
"""

_HEADER_HTML = """
<header class="vv-header">
  <h1 class="vv-title">VāṇiVerse</h1>
  <p class="vv-subtitle">Multilingual Telugu · Tenglish · English PDF Q&A</p>
</header>
"""

with gr.Blocks(title="VāṇiVerse — Reading Room") as demo:
    with gr.Column(elem_id="vaniverse-shell"):
        gr.HTML(_HEADER_HTML, elem_id="vaniverse-header")

        _setup_error = _provider_config_error(_ACTIVE_PROVIDER)
        if _setup_error:
            gr.Markdown(
                f"**Setup needed:** {_setup_error} You can also paste a personal "
                "Groq key below for this session.",
                elem_classes=["vv-notice"],
            )

        with gr.Row(elem_id="vaniverse-toolbar"):
            index_status = gr.Markdown(
                value=_index_status_markdown(),
                scale=8,
                min_width=200,
                elem_id="vaniverse-index-status",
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
            height=480,
            container=False,
            feedback_options=None,
            placeholder=(
                "Ask a question in Telugu, Tenglish, or English — "
                "or pick an example below."
            ),
            elem_id="vaniverse-chat",
        )
        raw_history = gr.State(value=[])

        with gr.Row(elem_id="vaniverse-input-row"):
            question = gr.Textbox(
                show_label=False,
                placeholder="Ask in Telugu, Tenglish, or English...",
                lines=1,
                max_lines=4,
                scale=8,
                min_width=200,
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

        with gr.Accordion(
            "Use your own Groq key",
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

        with gr.Accordion(
            "Ask by voice",
            open=False,
            elem_id="vaniverse-voice",
        ):
            with gr.Column(elem_id="vaniverse-voice-body"):
                if _asr_available():
                    gr.Markdown(
                        "Record or upload a short clip in Telugu or English. "
                        "The transcript fills the question box so you can edit it "
                        "before asking."
                    )
                else:
                    gr.Markdown(
                        "Voice input is available in the Linux Docker image "
                        "(`tinyasr`). On this machine, type the question instead."
                    )
                voice_language = gr.Radio(
                    choices=["Telugu", "English"],
                    value="Telugu",
                    label="Spoken language",
                    elem_id="vaniverse-voice-lang",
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
                    elem_id="vaniverse-transcribe-button",
                )
                voice_status = gr.Markdown(elem_id="vaniverse-voice-status")

        with gr.Row(elem_id="vaniverse-chip-row"):
            for example_query in _EXAMPLE_QUERIES:
                example_chip = gr.Button(
                    example_query,
                    variant="secondary",
                    size="sm",
                    scale=0,
                    min_width=0,
                    elem_classes=["example-chip"],
                )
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

        with gr.Accordion(
            "Add a PDF to the reading room",
            open=False,
            elem_id="vaniverse-upload",
        ):
            with gr.Column(elem_id="vaniverse-upload-body"):
                gr.Markdown(
                    "Upload a PDF to ingest it with the existing pipeline: clean "
                    "Unicode extraction and automatic Tesseract OCR fallback at "
                    "300 DPI for scanned or legacy-font pages."
                )
                upload = gr.File(
                    label="PDF file",
                    file_types=[".pdf"],
                    type="filepath",
                    elem_id="vaniverse-file",
                )
                ingest_button = gr.Button(
                    "Ingest PDF",
                    variant="secondary",
                    elem_id="vaniverse-ingest-button",
                )
                ingest_status = gr.Markdown(elem_id="vaniverse-ingest-status")
                ingest_button.click(
                    ingest_pdf,
                    inputs=[upload],
                    outputs=[ingest_status, index_status],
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
