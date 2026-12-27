"""
Gradio entrypoint for deploying VāṇiVerse on Hugging Face Spaces.

A thin "Reading Room" UI over the existing ingestion, retrieval, and reasoning
modules. The FastAPI service, Streamlit UI, tests, and core logic are unchanged.
"""
from __future__ import annotations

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
from reasoning.generator import Generator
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
    "Who is the current Chief Minister of Andhra Pradesh?",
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


def _provider_config_error(provider: str) -> str | None:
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


def _run_rag(question: str, raw_history: list[dict]) -> dict[str, Any]:
    """Retrieve, prompt, generate, and optionally verify citations."""
    started = time.perf_counter()
    script = detect_script(question)
    normalized_query = normalize(question, transliterate=True)
    threshold = config.threshold_for_script(script)
    provider_name = _provider_name()
    result = _base_result(
        script=script,
        threshold=threshold,
        provider=provider_name,
    )

    config_error = _provider_config_error(provider_name)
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
        response = generator.generate(prompt, provider=provider_name)
    except LLMInferenceError as exc:
        result["answer"] = f"**LLM error:** {html.escape(exc.message)}"
        return _finish(result, started)
    except Exception as exc:
        logger.exception("Generation failed")
        result["answer"] = f"**Generation failed:** {html.escape(str(exc))}"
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
) -> tuple[str, list[dict], list[dict]]:
    """Handle one chat turn from the Gradio UI."""
    message = (message or "").strip()
    display_history = list(display_history or [])
    raw_history = list(raw_history or [])

    if not message:
        return "", display_history, raw_history

    display_history.append({"role": "user", "content": message})
    result = _run_rag(message, raw_history)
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


def ingest_pdf(file_obj: Any) -> tuple[str, str]:
    """Ingest an uploaded PDF using the existing parse -> chunk -> index pipeline."""
    if not file_obj:
        return _ingest_failure("Choose a PDF file first.")

    upload_path = Path(file_obj if isinstance(file_obj, (str, Path)) else file_obj.name)
    if not upload_path.exists():
        return _ingest_failure("The uploaded file could not be read.")

    filename = _safe_pdf_filename(upload_path.name)
    if filename is None:
        return _ingest_failure("Only PDF files are supported.")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    size = upload_path.stat().st_size
    if size <= 0:
        return _ingest_failure("The uploaded PDF is empty.")
    if size > max_bytes:
        return _ingest_failure(
            f"Upload exceeds the {config.MAX_UPLOAD_MB} MB limit."
        )

    destination = config.DATA_DIR / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if upload_path.resolve() != destination.resolve():
            shutil.copyfile(upload_path, destination)
    except Exception as exc:
        return _ingest_failure(f"Could not save the uploaded file: {exc}")

    hasher = hashlib.sha256()
    try:
        with open(destination, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
    except OSError as exc:
        return _ingest_failure(f"Could not read the uploaded file: {exc}")
    file_hash = hasher.hexdigest()

    try:
        parsed_doc = parse_document(destination, extract_images=True)
    except UnsupportedFileTypeError as exc:
        return _ingest_failure(exc.message)
    except DocumentParseError as exc:
        return _ingest_failure(_document_error_message(exc))
    except OCREngineError as exc:
        return _ingest_failure(exc.message)
    except Exception as exc:
        return _ingest_failure(f"Document parsing failed: {exc}")

    if parsed_doc.total_pages > config.MAX_PDF_PAGES:
        return _ingest_failure(
            f"Document has {parsed_doc.total_pages} pages, over the "
            f"{config.MAX_PDF_PAGES}-page limit."
        )

    try:
        chunks = chunk_document(parsed_doc)
    except Exception as exc:
        return _ingest_failure(f"Chunking failed: {exc}")

    if not chunks:
        ocr_unavailable = parsed_doc.doc_metadata.get("ocr_unavailable")
        if ocr_unavailable:
            return _ingest_failure(
                "Document produced zero chunks and no OCR engine is available "
                f"({ocr_unavailable}). Install Tesseract with Telugu data, or "
                "upload a text PDF."
            )
        return _ingest_failure(
            "Document produced zero chunks. It may be empty or image-only."
        )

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
        return _ingest_failure(f"Indexing failed: {getattr(exc, 'message', str(exc))}")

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
    return status, _index_status_markdown()


# ══════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ══════════════════════════════════════════════════════════════════════════════

_ACTIVE_PROVIDER = _provider_name()

with gr.Blocks(title="VāṇiVerse — Reading Room") as demo:
    gr.Markdown(
        "# VāṇiVerse\n"
        "Grounded question answering for Telugu, Tenglish (Romanized Telugu), "
        "and English PDFs — with inline source citations."
    )

    _setup_error = _provider_config_error(_ACTIVE_PROVIDER)
    if _setup_error:
        gr.Markdown(f"> **Setup needed:** {_setup_error}")

    index_status = gr.Markdown(value=_index_status_markdown())

    chatbot = gr.Chatbot(label="Reading Room", height=520)
    raw_history = gr.State(value=[])

    with gr.Row():
        question = gr.Textbox(
            label="Question",
            placeholder="Ask in Telugu, Tenglish, or English...",
            lines=1,
            max_lines=4,
            scale=6,
        )
        ask_button = gr.Button("Ask", variant="primary", scale=1)

    clear_button = gr.Button("Clear conversation", variant="secondary")

    gr.Examples(
        examples=[[query] for query in _EXAMPLE_QUERIES],
        inputs=[question],
        label="Try an example",
        cache_examples=False,
    )

    ask_button.click(
        respond,
        inputs=[question, chatbot, raw_history],
        outputs=[question, chatbot, raw_history],
    )
    question.submit(
        respond,
        inputs=[question, chatbot, raw_history],
        outputs=[question, chatbot, raw_history],
    )
    clear_button.click(
        clear_chat,
        inputs=None,
        outputs=[chatbot, raw_history, question],
    )

    with gr.Accordion("Add a PDF to the reading room", open=False):
        gr.Markdown(
            "Upload a PDF to ingest it with the existing pipeline: clean Unicode "
            "extraction and automatic Tesseract OCR fallback at 300 DPI for scanned "
            "or legacy-font pages."
        )
        upload = gr.File(label="PDF file", file_types=[".pdf"], type="filepath")
        ingest_button = gr.Button("Ingest PDF", variant="secondary")
        ingest_status = gr.Markdown()
        ingest_button.click(
            ingest_pdf,
            inputs=[upload],
            outputs=[ingest_status, index_status],
        )


if __name__ == "__main__":
    demo.launch()
