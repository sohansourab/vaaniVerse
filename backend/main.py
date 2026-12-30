"""FastAPI application for the offline-first VāṇiVerse v2 interface."""
from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from starlette.concurrency import run_in_threadpool

from backend.workspaces import WorkspaceError, WorkspaceManager
from retrieval.query_expansion import expansion_mode
from core import security
from core.config import (
    BASE_DIR,
    CITATION_VERIFY_ENABLED,
    GROQ_MODEL,
    MAX_UPLOAD_MB,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TOP_K,
    threshold_for_script,
)
from core.exceptions import LLMInferenceError, VaaniverseBaseError
from ingestion.normalizer import detect_script, normalize
from reasoning.generator import Generator, GroqProvider, OllamaProvider, redact_api_key
from reasoning.prompter import build_no_result_prompt, build_prompt
from reasoning.verify import verify_answer

logger = logging.getLogger(__name__)

SESSION_COOKIE = "vv_session"
SESSION_RE = re.compile(r"^[0-9a-f]{32}$")


def _flag_on(name: str) -> bool:
    return os.getenv(name, "off").strip().lower() in {"1", "true", "yes", "on"}


def session_isolation_enabled() -> bool:
    return _flag_on("V2_SESSION_ISOLATION")


def public_demo_enabled() -> bool:
    return _flag_on("V2_PUBLIC_DEMO")


def require_v2_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Require the deployment key unless this process is a public demo."""
    if public_demo_enabled():
        return
    security.require_api_key(x_api_key)

MAX_FILES_PER_UPLOAD = 20
DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


class WorkspaceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Workspace name cannot be blank.")
        return value


class PageUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    text: str = Field(..., strict=True, max_length=100_000)


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    question: str = Field(..., min_length=1, max_length=1000)
    doc_ids: list[str] | None = Field(default=None, max_length=1000)
    provider: Literal["ollama", "groq"] = "ollama"
    model: str | None = Field(default=None, min_length=1, max_length=200)
    groq_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    top_k: int = Field(default=TOP_K, ge=1, le=20)
    expand_query: bool = True
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be blank.")
        return value.strip()


def safe_filename(filename: str | None) -> str:
    if (
        not filename
        or not filename.strip()
        or filename in (".", "..")
        or any(c in filename for c in ("/", "\\", ":"))
        or any(ord(c) < 32 for c in filename)
    ):
        raise WorkspaceError(400, "Invalid filename: provide a filename without path components.")
    if not filename.lower().endswith(".pdf"):
        raise WorkspaceError(422, "Only PDF files are supported.")
    return filename


def _public_ollama_url() -> str:
    # Avoid exposing credentials that may be embedded in a configured URL.
    try:
        url = httpx.URL(OLLAMA_BASE_URL)
        return str(url.copy_with(username=None, password=None, query=None, fragment=None)).rstrip("/")
    except Exception:
        return ""


# Repeated UI polls and /ask model fallback should not hit Ollama every time.
# Failures expire quickly so a recovered server is noticed without waiting a full success TTL.
_OLLAMA_STATUS_SUCCESS_TTL_S = 20.0
_OLLAMA_STATUS_FAILURE_TTL_S = 3.0
_ollama_status_lock = threading.Lock()
_ollama_status_cache: tuple[float, tuple[str, str], dict] | None = None
_ollama_status_generation = 0


def _copy_ollama_status(payload: dict) -> dict:
    copied = dict(payload)
    copied["models"] = list(payload.get("models") or [])
    return copied


def clear_ollama_status_cache() -> None:
    """Drop the cached Ollama status so the next probe hits /api/tags."""
    global _ollama_status_cache, _ollama_status_generation
    with _ollama_status_lock:
        _ollama_status_cache = None
        _ollama_status_generation += 1


def _probe_ollama_status() -> dict:
    result = {
        "available": False,
        "reachable": False,
        "base_url": _public_ollama_url(),
        "models": [],
        "active_model": OLLAMA_MODEL,
        "default_model": OLLAMA_MODEL,
    }
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=1.5)
        response.raise_for_status()
        payload = response.json()
        models = []
        for entry in payload.get("models", []):
            if isinstance(entry, dict):
                name = entry.get("name") or entry.get("model")
                if isinstance(name, str) and name:
                    models.append(name)
        active = OLLAMA_MODEL
        if models and active not in models and f"{active}:latest" not in models:
            active = models[0]
        result.update(available=True, reachable=True, models=models, active_model=active)
    except Exception:
        pass
    return result


def ollama_status() -> dict:
    global _ollama_status_cache
    cache_key = (OLLAMA_BASE_URL, OLLAMA_MODEL)
    now = time.monotonic()
    with _ollama_status_lock:
        cached = _ollama_status_cache
        if cached is not None and cached[1] == cache_key and now < cached[0]:
            return _copy_ollama_status(cached[2])
        generation = _ollama_status_generation
    result = _probe_ollama_status()
    ttl = (
        _OLLAMA_STATUS_SUCCESS_TTL_S
        if result["available"]
        else _OLLAMA_STATUS_FAILURE_TTL_S
    )
    stored = _copy_ollama_status(result)
    with _ollama_status_lock:
        if generation == _ollama_status_generation:
            _ollama_status_cache = (time.monotonic() + ttl, cache_key, stored)
    return _copy_ollama_status(stored)


class PullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(..., strict=True, min_length=1, max_length=200)

    @field_validator("model")
    @classmethod
    def valid_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Model name cannot be blank.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", value) or ".." in value:
            raise ValueError("Invalid model name.")
        return value


class _RequestGenerator(Generator):
    """Use one provider instance for a single request."""

    def __init__(self, provider):
        self.default_provider = provider.name
        self._providers = {provider.name: provider}

    def get_provider(self, name: str | None = None):
        return next(iter(self._providers.values()))


def generate_answer(package, request: AskRequest):
    key = request.groq_api_key.get_secret_value().strip() if request.groq_api_key else ""

    def groq(model: str):
        return _RequestGenerator(GroqProvider(api_key=key, model=model)).generate(
            package, provider="groq"
        )

    try:
        if request.provider == "groq":
            if not key:
                raise WorkspaceError(400, "Provide a Groq API key to use Groq.")
            response = groq(request.model or GROQ_MODEL)
        else:
            model = request.model
            if not model:
                model = OLLAMA_MODEL
                status = ollama_status()
                installed = status["models"]
                if installed and model not in installed and f"{model}:latest" not in installed:
                    model = installed[0]
            options = {"max_retries": 0} if key else {}
            provider = OllamaProvider(model=model, **options)
            try:
                response = _RequestGenerator(provider).generate(package, provider="ollama")
            except LLMInferenceError:
                if not key:
                    raise
                response = groq(GROQ_MODEL)
    except LLMInferenceError:
        if request.provider == "groq" or key:
            raise WorkspaceError(
                502, "Answer generation failed. Check Ollama or your Groq key and try again."
            ) from None
        raise WorkspaceError(
            502, "Local Ollama generation failed. Start Ollama and select an installed model."
        ) from None
    return response, key


def redact(value, key: str):
    if not key:
        return value
    if isinstance(value, str):
        return redact_api_key(value, key)
    if isinstance(value, list):
        return [redact(v, key) for v in value]
    if isinstance(value, dict):
        return {k: redact(v, key) for k, v in value.items()}
    return value


def create_app(root: Path | str | None = None) -> FastAPI:
    clear_ollama_status_cache()
    workspace_root = Path(
        root or os.getenv("VAANIVERSE_WORKSPACES_DIR") or (BASE_DIR / "workspaces")
    )
    manager = WorkspaceManager(workspace_root)
    session_managers: dict[str, WorkspaceManager] = {}
    session_guard = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vaaniverse-index")

    def manager_for_session(session_id: str) -> WorkspaceManager:
        if not SESSION_RE.fullmatch(session_id):
            raise WorkspaceError(404, "Workspace not found.")
        with session_guard:
            cached = session_managers.get(session_id)
            if cached is None:
                cached = WorkspaceManager(workspace_root / "sessions" / session_id)
                session_managers[session_id] = cached
            return cached

    def current_manager(request: Request) -> WorkspaceManager:
        if not session_isolation_enabled():
            return manager
        return manager_for_session(request.state.vv_session)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        executor.shutdown(wait=True)

    app = FastAPI(title="VāṇiVerse v2 API", version="2.0.0", lifespan=lifespan)
    app.state.workspaces = manager

    configured = os.getenv("VAANIVERSE_V2_CORS_ORIGINS", "")
    origins = [o.strip() for o in configured.split(",") if o.strip()] or DEFAULT_ORIGINS

    allowed_hosts = {"localhost", "127.0.0.1", "::1", "testserver"}
    allowed_hosts.update(
        h.strip().lower()
        for h in os.getenv("VAANIVERSE_V2_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    )

    @app.middleware("http")
    async def protect_local_api(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            host = (request.url.hostname or "").lower()
            if host not in allowed_hosts:
                return JSONResponse(status_code=403, content={"detail": "Host not allowed."})
            origin = request.headers.get("origin")
            same_origin = f"{request.url.scheme}://{request.url.netloc}"
            if origin and origin not in origins and origin != same_origin:
                return JSONResponse(status_code=403, content={"detail": "Origin not allowed."})
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.middleware("http")
    async def bind_browser_session(request: Request, call_next):
        if not session_isolation_enabled():
            return await call_next(request)
        supplied = request.cookies.get(SESSION_COOKIE, "")
        session_id = supplied if SESSION_RE.fullmatch(supplied) else uuid.uuid4().hex
        request.state.vv_session = session_id
        response = await call_next(request)
        if supplied != session_id:
            response.set_cookie(
                SESSION_COOKIE,
                session_id,
                httponly=True,
                samesite="lax",
                secure=request.url.scheme == "https",
                path="/",
            )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.exception_handler(WorkspaceError)
    async def workspace_error(request: Request, exc: WorkspaceError):
        return JSONResponse(status_code=exc.status, content={"detail": exc.message})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Never echo request bodies: they may contain a user-supplied Groq key.
        errors = [
            {"type": e.get("type", "validation_error"), "loc": list(e.get("loc", [])),
             "msg": "Invalid request value."}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(VaaniverseBaseError)
    async def pipeline_error(request: Request, exc: VaaniverseBaseError):
        logger.error("V2 pipeline error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "The document pipeline failed. Check the local models and try again."},
        )

    router = APIRouter(prefix="/api", dependencies=[Depends(require_v2_api_key)])

    @router.get("/health")
    def health():
        return {"status": "ok", "version": "2.0.0"}

    @router.get("/ollama/status")
    def get_ollama_status():
        return ollama_status()

    @router.post("/ollama/pull")
    async def pull_ollama_model(body: PullRequest):
        from backend.ollama import pull_model
        return await pull_model(
            OLLAMA_BASE_URL, body.model, on_success=clear_ollama_status_cache
        )

    @router.get("/asr/status")
    def get_asr_status():
        try:
            from backend import asr
        except Exception as exc:
            logger.warning("ASR adapter unavailable (%s)", type(exc).__name__)
            return {
                "available": False,
                "reason": "TinyASR is unavailable. See frontend-v2/README.md for setup instructions.",
                "languages": [],
                "default_language": "te",
            }
        return asr.recognizer.status()

    @router.post("/transcribe")
    def transcribe_audio(
        file: UploadFile = File(...),
        language: str = Form(default="te"),
    ):
        try:
            try:
                from backend import asr
            except Exception as exc:
                logger.warning("ASR adapter unavailable (%s)", type(exc).__name__)
                raise WorkspaceError(
                    503, "TinyASR is unavailable. See frontend-v2/README.md for setup instructions."
                ) from None
            try:
                language = language.strip().lower()
                asr.recognizer.require(language)
                data = file.file.read(asr.MAX_AUDIO_BYTES + 1)
                return asr.recognizer.transcribe(
                    data,
                    language=language,
                    filename=file.filename or "",
                    content_type=file.content_type or "",
                )
            except asr.ASRError as exc:
                raise WorkspaceError(exc.status, exc.message) from None
            except Exception as exc:
                logger.error("Audio transcription failed (%s)", type(exc).__name__)
                raise WorkspaceError(500, "Local audio transcription failed.") from None
        finally:
            file.file.close()

    @router.post("/workspaces", status_code=201)
    def create_workspace(body: WorkspaceCreate, request: Request):
        return current_manager(request).create(body.name)

    @router.get("/workspaces")
    def list_workspaces(request: Request):
        return {"workspaces": current_manager(request).list_workspaces()}

    @router.get("/workspaces/{wid}/documents")
    def list_documents(wid: str, request: Request):
        return {"workspace_id": wid, "documents": current_manager(request).list_documents(wid)}

    @router.post("/workspaces/{wid}/documents")
    async def upload_documents(
        wid: str,
        request: Request,
        files: list[UploadFile] = File(...),
        background: bool = Query(default=False),
    ):
        current_manager(request).path(wid)
        if not files:
            raise WorkspaceError(400, "Upload at least one PDF.")
        if len(files) > MAX_FILES_PER_UPLOAD:
            raise WorkspaceError(413, f"Upload at most {MAX_FILES_PER_UPLOAD} PDFs at a time.")

        filenames = [safe_filename(file.filename) for file in files]
        uploads: list[dict] = []
        max_bytes = MAX_UPLOAD_MB * 1024 * 1024
        try:
            for file, filename in zip(files, filenames):
                if file.size is not None and file.size > max_bytes:
                    raise WorkspaceError(413, f"{filename} exceeds the {MAX_UPLOAD_MB} MB limit.")
                doc_id = uuid.uuid4().hex
                path = current_manager(request).stage(wid, doc_id)
                uploads.append({"id": doc_id, "filename": filename})
                written = 0
                with open(path, "wb") as handle:
                    while True:
                        block = await file.read(1024 * 1024)
                        if not block:
                            break
                        written += len(block)
                        if written > max_bytes:
                            raise WorkspaceError(
                                413, f"{filename} exceeds the {MAX_UPLOAD_MB} MB limit."
                            )
                        handle.write(block)
                if written == 0:
                    raise WorkspaceError(422, f"{filename} is empty.")
        except BaseException:
            for upload in uploads:
                current_manager(request).discard(wid, upload["id"])
            raise
        finally:
            for file in files:
                await file.close()

        job = current_manager(request).create_job(wid, uploads)
        if background:
            executor.submit(current_manager(request).run_job, wid, job["id"], uploads)
            return JSONResponse(status_code=202, content=job)

        result = await run_in_threadpool(current_manager(request).run_job, wid, job["id"], uploads)
        if result["status"] == "failed":
            first = result["errors"][0]
            return JSONResponse(
                status_code=first["status"],
                content={"detail": first["detail"], **result},
            )
        return result

    @router.get("/workspaces/{wid}/jobs/{job_id}")
    def get_job(wid: str, job_id: str, request: Request):
        return current_manager(request).get_job(wid, job_id)

    @router.delete("/workspaces/{wid}/documents/{doc_id}")
    def delete_document(wid: str, doc_id: str, request: Request):
        return current_manager(request).delete_document(wid, doc_id)

    @router.get("/workspaces/{wid}/documents/{doc_id}/pages")
    def list_pages(wid: str, doc_id: str, request: Request):
        return current_manager(request).list_pages(wid, doc_id)

    @router.get("/workspaces/{wid}/documents/{doc_id}/pages/{page_num}")
    def get_page(
        wid: str,
        doc_id: str,
        page_num: int,
        request: Request,
        format: Literal["json", "png", "text"] = Query(default="json"),
        chunk_id: str | None = Query(default=None, max_length=200),
    ):
        result = current_manager(request).get_page(
            wid,
            doc_id,
            page_num,
            include_image=format != "text",
            chunk_id=chunk_id,
            raw_image=format == "png",
        )
        if format == "png":
            return Response(content=result, media_type="image/png")
        return result

    @router.patch("/workspaces/{wid}/documents/{doc_id}/pages/{page_num}")
    def update_page(wid: str, doc_id: str, page_num: int, body: PageUpdate, request: Request):
        return current_manager(request).update_page(wid, doc_id, page_num, body.text)

    @router.post("/workspaces/{wid}/ask")
    def ask(wid: str, body: AskRequest, request: Request):
        script = detect_script(body.question)
        normalized = normalize(body.question, transliterate=True)
        if not normalized:
            raise WorkspaceError(422, "Question cannot be blank.")
        threshold = (
            body.score_threshold
            if body.score_threshold is not None
            else threshold_for_script(script)
        )
        expansion_info: dict = {"method": "off", "queries": []}
        expansion_model = None
        if body.provider == "ollama" and body.expand_query:
            expansion_model = body.model
            if not expansion_model and expansion_mode() == "llm":
                status = ollama_status()
                installed = status["models"]
                if installed and OLLAMA_MODEL not in installed and f"{OLLAMA_MODEL}:latest" not in installed:
                    expansion_model = installed[0]
        chunks, selected, reranked = current_manager(request).retrieve(
            wid, normalized, body.doc_ids, body.top_k, threshold,
            original_query=body.question,
            expansion_model=expansion_model,
            expand=body.expand_query,
            expansion_info=expansion_info,
        )
        history = [turn.model_dump() for turn in body.history]

        if not chunks:
            package = build_no_result_prompt(normalized, script, history=history)
            if script == "telugu":
                answer = "ఈ సమాచారం అందుబాటులో లేదు."
            elif script == "mixed":
                answer = (
                    "ఈ సమాచారం అందుబాటులో లేదు. / "
                    "The requested information is not available in the provided sources."
                )
            else:
                from ingestion.normalizer import is_english_query
                answer = (
                    "ఈ సమాచారం అందుబాటులో లేదు."
                    if script == "roman" and not is_english_query(normalized)
                    else "The requested information is not available in the provided sources."
                )
            return {
                "workspace_id": wid,
                "question": body.question,
                "answer": answer,
                "query_script": script,
                "model": None,
                "provider": None,
                "sources_used": [],
                "total_chunks_retrieved": 0,
                "doc_ids": selected,
                "hybrid": True,
                "reranked": reranked,
                "verification": None,
                "query_expansion": expansion_info,
            }

        package = build_prompt(normalized, chunks, script, history=history)
        response, key = generate_answer(package, body)
        current_manager(request).ensure_documents(wid, selected)

        sources = []
        for i, chunk in enumerate(package.context_chunks, start=1):
            sources.append({
                "number": i,
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.metadata["doc_id"],
                "source": chunk.metadata.get("source", ""),
                "page_number": chunk.metadata.get("page_number"),
                "score": round(float(chunk.score), 4),
                "retrieval_score": round(float(chunk.retrieval_score), 4),
                "script": chunk.metadata.get("script", "unknown"),
                "text": chunk.text,
            })

        verification = None
        if CITATION_VERIFY_ENABLED:
            verification = verify_answer(response.answer, [c.text for c in chunks]).to_dict()

        result = {
            "workspace_id": wid,
            "question": body.question,
            "answer": response.answer,
            "query_script": script,
            "model": response.model,
            "provider": response.provider,
            "sources_used": sources,
            "total_chunks_retrieved": len(chunks),
            "doc_ids": selected,
            "hybrid": True,
            "reranked": reranked,
            "verification": verification,
            "query_expansion": expansion_info,
        }
        return redact(result, key)

    app.include_router(router)

    dist = BASE_DIR / "frontend-v2" / "dist"
    if (dist / "index.html").is_file():
        if (dist / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def frontend():
            return FileResponse(dist / "index.html")

        @app.get("/{asset_path:path}", include_in_schema=False)
        def frontend_asset(asset_path: str):
            if asset_path == "api" or asset_path.startswith("api/"):
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            candidate = (dist / asset_path).resolve()
            dist_root = dist.resolve()
            if candidate.is_file() and dist_root in candidate.parents:
                return FileResponse(candidate)
            return JSONResponse({"detail": "Not Found"}, status_code=404)

    return app


def __getattr__(name: str):
    # Lazy default app keeps test imports from creating the real workspaces directory.
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
