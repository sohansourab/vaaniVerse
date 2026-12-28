"""Decoupled, lightweight VāṇiVerse RAG API.

Run from the repository root: uvicorn backend.main:app --port 8000
"""
import contextvars
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("VECTOR_BACKEND", "faiss")
os.environ.setdefault("HYBRID_ENABLED", "true")
os.environ.setdefault("SCORE_THRESHOLD_TELUGU", "0.41")
os.environ.setdefault("SCORE_THRESHOLD_ROMAN", "0.40")
os.environ.setdefault("OCR_ENGINE", "tesseract")
os.environ.setdefault("OCR_DPI", "300")

import faiss
import pymupdf
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr

from core import config
from core.exceptions import (
    DocumentParseError,
    EmbeddingError,
    IndexNotFoundError,
    LLMInferenceError,
    OCREngineError,
    UnsupportedFileTypeError,
)
from core.security import (
    auth_configured,
    ingest_rate_limit_guard,
    rate_limit_guard,
    require_api_key,
    telemetry_middleware,
)
from ingestion.chunker import TextChunk, chunk_document
from ingestion.normalizer import detect_script, normalize
from ingestion.parser import PIPELINE_VERSION, parse_document
from reasoning.generator import GeneratedResponse, Generator, GroqProvider
from reasoning.prompter import PromptPackage, build_no_result_prompt, build_prompt
from reasoning.verify import verify_answer
from retrieval import embeddings
from retrieval.vector_store import FAISSVectorStore, VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vaaniverse.backend")

_store_lock = threading.RLock()
_ingest_lock = threading.Lock()
_store: VectorStore | None = None
_seed_pending = False

_request_secrets: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "vaaniverse_request_secrets", default=()
)


def _redact(text: str) -> str:
    for secret in _request_secrets.get():
        if secret:
            text = text.replace(secret, "***")
    return text


class _RedactSecrets(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _request_secrets.get():
            message = record.getMessage()
            redacted = _redact(message)
            if redacted != message:
                record.msg = redacted
                record.args = ()
        return True


logging.getLogger("reasoning.generator").addFilter(_RedactSecrets())
logger.addFilter(_RedactSecrets())


# ── Index storage ──────────────────────────────────────────────────────────────

def _index_paths() -> tuple[Path, Path]:
    """Separate index per embedding model; the original BGE-M3 index is kept."""
    provider = embeddings.get_provider()
    model = embeddings.get_model_name(provider)
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", f"{provider}-{model}").strip("-").lower()
    directory = Path(os.getenv("VAANIVERSE_INDEX_DIR") or (config.INDEX_DIR / "api"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{slug}.faiss", directory / f"{slug}.json"


def _new_store() -> VectorStore:
    index_path, meta_path = _index_paths()
    store = VectorStore(backend="faiss")
    store._store = FAISSVectorStore(
        index_path=str(index_path), meta_path=str(meta_path)
    )
    return store


def _clone_store(store: VectorStore) -> VectorStore:
    """Copy the index so a failed write leaves the active index unchanged."""
    clone = _new_store()
    source = store._store
    if isinstance(source, FAISSVectorStore) and source._index is not None:
        clone._store._index = faiss.clone_index(source._index)
        clone._store._metadata = [dict(record) for record in source._metadata]
    return clone


def _seed_records() -> list[dict]:
    if os.getenv("SEED_SAMPLE_INDEX", "true").lower() != "true":
        return []
    path = config.INDEX_DIR / "vaaniverse_meta.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        records = json.load(handle)
    return records if isinstance(records, list) else []


def _get_store() -> VectorStore:
    global _store, _seed_pending
    with _store_lock:
        if _store is None:
            try:
                store = _new_store()
            except EmbeddingError as exc:
                raise HTTPException(status_code=503, detail=exc.message) from None
            try:
                store.load()
                _seed_pending = False
            except IndexNotFoundError:
                _seed_pending = bool(_seed_records())
            _store = store
        return _store


def _seed_chunks(exclude_source: str | None = None) -> list[TextChunk]:
    chunks = []
    for record in _seed_records():
        if exclude_source is not None and record.get("source") == exclude_source:
            continue
        text = record.get("text", "")
        if not text:
            continue
        chunks.append(
            TextChunk(
                chunk_id=record.get("chunk_id", str(len(chunks))),
                text=text,
                token_len=len(text.split()),
                metadata={
                    key: value
                    for key, value in record.items()
                    if key not in ("chunk_id", "text")
                },
            )
        )
    return chunks


def _ensure_seed() -> VectorStore:
    """Re-embed the bundled sample passages lazily on first use."""
    global _store, _seed_pending
    with _store_lock:
        store = _get_store()
        if _seed_pending:
            chunks = _seed_chunks()
            candidate = _new_store()
            if chunks:
                candidate.index_chunks(chunks, show_progress=False, persist=True)
            _store = candidate
            _seed_pending = False
        return _store


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _get_store()
    except HTTPException:
        logger.warning("Index was not loaded because the embedding provider is invalid.")
    yield


app = FastAPI(
    title="VāṇiVerse API",
    description="Telugu, Tenglish, and English PDF question answering.",
    version="1.0.0",
    lifespan=lifespan,
)


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]


app.middleware("http")(telemetry_middleware)
# CORS is outermost so error responses are readable by the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "X-Groq-API-Key", "X-Upload-ID"],
    expose_headers=["X-Request-ID"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Omit submitted input: it may contain a user's API key.
    errors = [
        {"loc": list(error.get("loc", [])), "msg": error.get("msg", "Invalid value"),
         "type": error.get("type", "value_error")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


def _optional_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    if config.REQUIRE_AUTH_FOR_ALL:
        require_api_key(x_api_key)


# ── Schemas ────────────────────────────────────────────────────────────────────

class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    groq_api_key: SecretStr | None = Field(default=None, repr=False)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)
    filter_source: str | None = None
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)


class IngestResponse(BaseModel):
    status: str
    source: str
    chunks_count: int
    pages: int


# ── Progress ───────────────────────────────────────────────────────────────────

_progress: OrderedDict[str, dict] = OrderedDict()
_progress_lock = threading.Lock()
_UPLOAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,80}$")


def _set_progress(upload_id: str | None, stage: str) -> None:
    if not upload_id:
        return
    with _progress_lock:
        _progress[upload_id] = {"stage": stage}
        _progress.move_to_end(upload_id)
        while len(_progress) > 200:
            _progress.popitem(last=False)


@app.get("/api/ingest/progress/{upload_id}", dependencies=[Depends(_optional_auth)])
def ingest_progress(upload_id: str):
    with _progress_lock:
        return dict(_progress.get(upload_id, {"stage": "uploading"}))


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "VāṇiVerse API", "health": "/api/health", "docs": "/docs"}


@app.get("/api/health")
def health(request: Request):
    try:
        provider = embeddings.get_provider()
        model = embeddings.get_model_name(provider)
        with _store_lock:
            store = _get_store()
            if _seed_pending:
                seed = _seed_records()
                total = len(seed)
                sources = sorted({r.get("source", "unknown") for r in seed})
            else:
                total = store.total_vectors
                sources = store.sources()
            pending = _seed_pending
    except (EmbeddingError, HTTPException):
        provider, model = "unknown", ""
        total, sources, pending = 0, [], False

    result = {
        "status": "ok",
        "total_vectors": total,
        "sources": sources,
        "embedding_provider": provider,
        "embedding_model": model,
        "embeddings_configured": embeddings.is_configured(),
        "sample_index_pending": pending,
        "llm_provider": "groq",
        "groq_model": config.GROQ_MODEL,
        "groq_configured": bool(config.GROQ_API_KEY),
        "hybrid_enabled": config.HYBRID_ENABLED,
        "auth_configured": auth_configured(),
        "require_auth_for_all": config.REQUIRE_AUTH_FOR_ALL,
        "max_upload_mb": config.MAX_UPLOAD_MB,
    }
    if config.REQUIRE_AUTH_FOR_ALL:
        try:
            require_api_key(request.headers.get("x-api-key"))
        except HTTPException:
            # Keep platform liveness checks working without exposing document names.
            result["sources"] = []
    return result


def _validate_filename(filename: str | None) -> str:
    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="A valid filename is required.")
    if (
        "/" in filename
        or "\\" in filename
        or ":" in filename
        or any(ord(char) < 32 for char in filename)
        or filename in (".", "..")
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename: path components and traversal are not allowed.",
        )
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only PDF files are supported.")
    if len(filename.encode("utf-8")) > 200:
        raise HTTPException(status_code=400, detail="The filename is too long.")
    return filename


def _check_pages(path: Path) -> None:
    """Reject documents over the page limit before running OCR."""
    try:
        with open(path, "rb") as handle:
            if b"%PDF-" not in handle.read(1024):
                return  # The existing parser reports the invalid PDF.
        with pymupdf.open(str(path)) as doc:
            count = doc.page_count
    except Exception:
        return  # Let the existing parser produce its detailed error.
    if count > config.MAX_PDF_PAGES:
        raise HTTPException(
            status_code=413,
            detail=f"Document has {count} pages, over the {config.MAX_PDF_PAGES}-page limit.",
        )


@app.post(
    "/api/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_api_key), Depends(ingest_rate_limit_guard)],
)
def ingest(
    file: UploadFile = File(...),
    x_upload_id: str | None = Header(default=None, alias="X-Upload-ID"),
) -> IngestResponse:
    global _store, _seed_pending

    filename = _validate_filename(file.filename)
    upload_id = x_upload_id if x_upload_id and _UPLOAD_ID.fullmatch(x_upload_id) else None
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(status_code=413, detail=f"Upload exceeds the {config.MAX_UPLOAD_MB} MB limit.")

    temp = tempfile.TemporaryDirectory(prefix="vaaniverse-", ignore_cleanup_errors=True)
    try:
        path = Path(temp.name) / filename
        hasher = hashlib.sha256()
        written = 0
        _set_progress(upload_id, "uploading")
        with open(path, "wb") as handle:
            while True:
                block = file.file.read(1024 * 1024)
                if not block:
                    break
                written += len(block)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds the {config.MAX_UPLOAD_MB} MB limit.",
                    )
                hasher.update(block)
                handle.write(block)
        if written == 0:
            raise HTTPException(status_code=422, detail="The uploaded PDF is empty.")
        file_hash = hasher.hexdigest()

        # One ingestion at a time keeps OCR memory bounded on free-tier hosts.
        with _ingest_lock:
            with _store_lock:
                store = _get_store()
                existing = [
                    record for record in store.catalog()
                    if record.get("source") == filename
                ]
                if existing and all(
                    record.get("file_hash") == file_hash
                    and record.get("pipeline_version") == PIPELINE_VERSION
                    for record in existing
                ):
                    _set_progress(upload_id, "done")
                    return IngestResponse(
                        status="skipped_unchanged",
                        source=filename,
                        chunks_count=len(existing),
                        pages=int(existing[0].get("total_pages") or 0),
                    )

            _set_progress(upload_id, "reading")
            try:
                _check_pages(path)
                parsed = parse_document(path, extract_images=False)
            except HTTPException:
                raise
            except UnsupportedFileTypeError as exc:
                raise HTTPException(status_code=400, detail=exc.message) from None
            except DocumentParseError as exc:
                reason = (exc.details or {}).get("reason")
                detail = {
                    "encrypted": "PDF is encrypted or password-protected and cannot be processed.",
                    "not_pdf": "Uploaded file is not a valid PDF.",
                    "corrupt": "PDF is corrupted or unreadable.",
                }.get(reason, exc.message)
                raise HTTPException(status_code=422, detail=detail) from None
            except OCREngineError as exc:
                raise HTTPException(status_code=422, detail=exc.message) from None
            except Exception as exc:
                logger.warning("Document parsing failed (%s).", type(exc).__name__)
                raise HTTPException(status_code=422, detail="Document parsing failed.") from None

            pages = parsed.total_pages
            _set_progress(upload_id, "chunking")
            try:
                chunks = chunk_document(parsed)
            except Exception as exc:
                logger.warning("Chunking failed (%s).", type(exc).__name__)
                raise HTTPException(status_code=500, detail="Document chunking failed.") from None

            if not chunks:
                if parsed.doc_metadata.get("ocr_unavailable"):
                    raise HTTPException(
                        status_code=422,
                        detail="No text was found and OCR is unavailable. "
                               "Install Tesseract with Telugu data or upload a text PDF.",
                    )
                raise HTTPException(
                    status_code=422,
                    detail="Document produced zero chunks. It may be empty or image-only.",
                )
            del parsed

            for chunk in chunks:
                chunk.metadata["file_hash"] = file_hash
                chunk.metadata["source"] = filename
                chunk.metadata["pipeline_version"] = PIPELINE_VERSION

            _set_progress(upload_id, "embedding")
            try:
                vectors = embeddings.embed_chunks(chunks, show_progress=False)
                with _store_lock:
                    store = _get_store()
                    if _seed_pending:
                        candidate = _new_store()
                        seed = _seed_chunks(exclude_source=filename)
                        if seed:
                            candidate.index_chunks(seed, show_progress=False, persist=False)
                    else:
                        candidate = _clone_store(store)
                        candidate.remove_source(filename, persist=False)

                    _set_progress(upload_id, "saving")
                    candidate._store.add(chunks, vectors)
                    candidate._store.save()
                    _store = candidate
                    _seed_pending = False
            except EmbeddingError as exc:
                raise HTTPException(status_code=502, detail=exc.message) from None
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Indexing failed (%s).", type(exc).__name__)
                raise HTTPException(status_code=500, detail="Indexing the document failed.") from None

        _set_progress(upload_id, "done")
        return IngestResponse(
            status="success", source=filename, chunks_count=len(chunks), pages=pages
        )
    except BaseException:
        _set_progress(upload_id, "failed")
        raise
    finally:
        temp.cleanup()


def _generate(prompt: PromptPackage, key: str) -> GeneratedResponse:
    """Use a request-scoped Groq provider; never cache the caller's key."""
    provider = GroqProvider(api_key=key)
    generator = Generator(provider="groq")
    generator._providers["groq"] = provider
    try:
        return generator.generate(prompt, provider="groq")
    finally:
        client = getattr(provider, "_client", None)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        provider._api_key = ""
        generator._providers.clear()


def _elapsed(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


@app.post("/api/ask", dependencies=[Depends(_optional_auth), Depends(rate_limit_guard)])
def ask(
    body: AskRequest,
    x_groq_api_key: str | None = Header(default=None, alias="X-Groq-API-Key"),
):
    started = time.perf_counter()
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    body_key = body.groq_api_key.get_secret_value().strip() if body.groq_api_key else ""
    user_key = (x_groq_api_key or "").strip() or body_key
    key = user_key or config.GROQ_API_KEY
    if not key:
        raise HTTPException(
            status_code=503,
            detail="No Groq API key is available. Enter your own Groq key in the sidebar "
                   "or set GROQ_API_KEY on the server.",
        )
    if len(key) > 512 or any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise HTTPException(status_code=422, detail="The Groq API key format is invalid.")

    token = _request_secrets.set(tuple(s for s in (user_key, config.GROQ_API_KEY) if s))
    try:
        script = detect_script(question)
        normalized = normalize(question, transliterate=True)
        threshold = config.threshold_for_script(script)
        timings = {"normalize_ms": _elapsed(started)}

        retrieve_started = time.perf_counter()
        try:
            with _store_lock:
                store = _ensure_seed()
                if store.total_vectors == 0:
                    raise HTTPException(
                        status_code=409,
                        detail="No documents are indexed yet. Upload a PDF first.",
                    )
                chunks = store.query(
                    query_text=normalized,
                    top_k=body.top_k,
                    score_threshold=threshold,
                    filter_by={"source": body.filter_source} if body.filter_source else None,
                )
                hybrid = config.HYBRID_ENABLED and not store.reranking_active
        except HTTPException:
            raise
        except IndexNotFoundError:
            raise HTTPException(
                status_code=409, detail="No documents are indexed yet. Upload a PDF first."
            ) from None
        except EmbeddingError as exc:
            raise HTTPException(status_code=502, detail=_redact(exc.message)) from None
        except Exception as exc:
            logger.warning("Retrieval failed (%s).", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Document retrieval failed.") from None
        timings["retrieve_ms"] = _elapsed(retrieve_started)

        history = [turn.model_dump() for turn in body.history]
        try:
            if chunks:
                prompt = build_prompt(normalized, chunks, script, history=history)
            else:
                prompt = build_no_result_prompt(normalized, script, history=history)
        except Exception as exc:
            logger.warning("Prompt construction failed (%s).", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Could not build the answer prompt.") from None

        llm_started = time.perf_counter()
        try:
            response = _generate(prompt, key)
        except LLMInferenceError as exc:
            raise HTTPException(status_code=502, detail=_redact(exc.message)) from None
        except Exception as exc:
            logger.warning("Generation failed (%s).", type(exc).__name__)
            raise HTTPException(status_code=502, detail="Answer generation failed.") from None
        timings["llm_ms"] = _elapsed(llm_started)

        answer = _redact(response.answer or "No answer generated.")
        verification = None
        verify_started = time.perf_counter()
        if chunks and config.CITATION_VERIFY_ENABLED:
            try:
                verification = verify_answer(answer, [chunk.text for chunk in chunks]).to_dict()
            except Exception as exc:
                logger.warning("Citation verification failed (%s).", type(exc).__name__)
        timings["verify_ms"] = _elapsed(verify_started)
        timings["total_ms"] = _elapsed(started)

        result = {
            "answer": answer,
            "citations": response.sources_used if chunks else [],
            "metadata": {
                "question": question,
                "script": script,
                "provider": response.provider,
                "model": response.model,
                "embedding_provider": embeddings.get_provider(),
                "embedding_model": embeddings.get_model_name(),
                "hybrid": hybrid,
                "chunks_count": len(chunks),
                "score_threshold": threshold,
                "latency_ms": timings["total_ms"],
                "timings_ms": timings,
                "verification": verification,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "byok": bool(user_key),
            },
        }
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})
    finally:
        _request_secrets.reset(token)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT") or config.API_PORT),
    )
