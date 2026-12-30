"""Persistent, isolated document workspaces for VāṇiVerse v2."""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import pymupdf

from core import config
from core.config import (
    HYBRID_CANDIDATES,
    MAX_PDF_PAGES,
    RERANK_CANDIDATES,
    RERANK_THRESHOLD,
    TOP_K,
)
from core.exceptions import DocumentParseError, OCREngineError, UnsupportedFileTypeError
from ingestion.chunker import chunk_document, chunk_page
from ingestion.normalizer import is_tenglish_query, normalize
from ingestion.parser import (
    PIPELINE_VERSION,
    ParsedDocument,
    ParsedPage,
    _looks_like_corrupted_text,
    parse_document,
)
from retrieval.embeddings import EMBEDDING_DIM, embed_chunks, embed_query
from retrieval.hybrid import BM25Index
from retrieval.query_expansion import (
    env_float,
    expand_query,
    latin_tenglish_query,
    latin_tenglish_supported,
)
from retrieval.vector_store import FAISSVectorStore, VectorStore

logger = logging.getLogger(__name__)

ID_RE = re.compile(r"^[0-9a-f]{32}$")

# Questions whose answers are almost never printed in the uploaded PDF.
# If retrieval still returns passages, keep them only when the passages
# actually contain the requested fact; otherwise abstain.
_OOD_INTENTS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"\b(author|writer)\b|రచయిత", re.I), re.compile(r"\b(author|written by)\b|రచయిత|రచించ", re.I)),
    (re.compile(r"\b(price|cost|isbn|publisher|published)\b", re.I), re.compile(r"\b(price|isbn|publisher|published)\b", re.I)),
    (re.compile(r"\b(weather|temperature)\b|వాతావరణం", re.I), re.compile(r"\b(weather|temperature|forecast)\b|వాతావరణం", re.I)),
    (re.compile(r"\b(salary|ctc|address|phone number)\b", re.I), re.compile(r"\b(salary|ctc|address|phone)\b", re.I)),
    (re.compile(r"\b(install|pytorch|faiss)\b", re.I), re.compile(r"\b(install|pytorch|faiss|pip)\b", re.I)),
    (re.compile(r"capital of|రాజధాని", re.I), re.compile(r"\bcapital\b|రాజధాని", re.I)),
)


def _drop_unsupported_ood(query: str, chunks: list) -> list:
    text = " ".join(getattr(chunk, "text", "") or "" for chunk in chunks)
    for intent, evidence in _OOD_INTENTS:
        if intent.search(query or "") and not evidence.search(text):
            return []
    return chunks

# PyMuPDF is not thread-safe; serialize parsing and model inference across workspaces.
_MODEL_LOCK = threading.RLock()

# Bound in-memory reuse of raw PDF parses. Edited workspace pages are never stored.
PARSE_CACHE_LIMIT = 32


def parse_cache_key(file_hash: str, *, extract_images: bool = False) -> tuple:
    """Identity of a raw parse: file bytes plus every setting that can change OCR/text."""
    return (
        file_hash,
        PIPELINE_VERSION,
        bool(extract_images),
        bool(config.OCR_ENABLED),
        str(config.OCR_ENGINE),
        str(config.OCR_LANG),
        int(config.OCR_DPI),
        bool(config.OCR_PREPROCESS),
        int(config.OCR_PSM),
        int(config.OCR_MIN_CHARS),
    )


def clone_parsed_document(parsed: ParsedDocument, path: Path, filename: str) -> ParsedDocument:
    """Copy a raw parse and retarget source metadata to this upload."""
    cloned = ParsedDocument(
        source_path=str(path),
        total_pages=parsed.total_pages,
        pages=[],
        doc_metadata=dict(parsed.doc_metadata),
    )
    cloned.doc_metadata["source"] = filename
    for page in parsed.pages:
        metadata = dict(page.metadata)
        metadata["source"] = filename
        cloned.pages.append(
            ParsedPage(
                page_number=page.page_number,
                raw_text=page.raw_text,
                normalized_text=page.normalized_text,
                images=list(page.images),
                metadata=metadata,
            )
        )
    return cloned


class WorkspaceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_bytes(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".write-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: Path, data: object) -> None:
    write_bytes(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


LOW_OCR_CONFIDENCE = 0.70


def page_quality(page: dict) -> dict:
    text = page.get("text") or ""
    engine = page.get("ocr_engine")
    confidence = page.get("ocr_confidence")
    if isinstance(confidence, (int, float)) and math.isfinite(confidence):
        confidence = float(confidence)
        if confidence > 1:
            confidence /= 100.0
    else:
        confidence = None
    edited = bool(page.get("edited", False))
    ocr_used = bool(page.get("ocr_used", bool(engine)))
    low_confidence = confidence is not None and confidence < LOW_OCR_CONFIDENCE
    compact = "".join(text.split())
    invalid = sum(
        1 for ch in compact if ch == "\ufffd" or 0xE000 <= ord(ch) <= 0xF8FF
    )
    garbled = _looks_like_corrupted_text(text) or (
        invalid > 0 and (invalid >= 3 or invalid / max(1, len(compact)) >= 0.05)
    )
    warnings = []
    if low_confidence and not edited:
        warnings.append("low_confidence")
    if garbled:
        warnings.append("garbled")
    if not compact and not edited:
        warnings.append("empty")
    return {
        "page_number": page["page_number"],
        "char_count": len(text),
        "ocr_used": ocr_used,
        "ocr_engine": engine,
        "ocr_confidence": confidence,
        "low_confidence": low_confidence,
        "garbled": garbled,
        "needs_review": bool(warnings),
        "warnings": warnings,
        "edited": edited,
        "edited_at": page.get("edited_at"),
    }


def passage_highlights(page, passage: str) -> list[dict]:
    """Locate a cited passage and return coordinates relative to the rendered page."""
    if not passage or not passage.strip():
        return []
    words = page.get_text("words")
    if not words:
        return []

    def key(value: str) -> str:
        return normalize(value, transliterate=True).casefold()

    pdf_tokens = [key(w[4]) for w in words]
    target = [key(w) for w in passage.split()]
    if not target:
        return []

    # Bound matching work for unusually dense pages.
    if len(pdf_tokens) > 5000 or len(target) > 5000:
        pdf_tokens = pdf_tokens[:5000]
        target = target[:5000]

    matcher = difflib.SequenceMatcher(None, pdf_tokens, target, autojunk=False)
    matched: set[int] = set()
    minimum = min(2, len(target))
    for block in matcher.get_matching_blocks():
        if block.size >= minimum:
            matched.update(range(block.a, block.a + block.size))

    # Transliteration can merge or change words; retry with the original spelling.
    if not matched:
        raw_pdf = [w[4].casefold() for w in words[:5000]]
        raw_target = [w.casefold() for w in passage.split()[:5000]]
        matcher = difflib.SequenceMatcher(None, raw_pdf, raw_target, autojunk=False)
        for block in matcher.get_matching_blocks():
            if block.size >= minimum:
                matched.update(range(block.a, block.a + block.size))

    lines: list[tuple[tuple[int, int], pymupdf.Rect]] = []
    previous = -2
    for i in sorted(matched):
        word = words[i]
        line = (word[5], word[6])
        rect = pymupdf.Rect(word[:4])
        if lines and previous == i - 1 and lines[-1][0] == line:
            lines[-1] = (line, lines[-1][1] | rect)
        else:
            lines.append((line, rect))
        previous = i

    bounds = page.rect
    result = []
    for _, rect in lines:
        rect = (rect * page.rotation_matrix) & bounds
        if rect.is_empty or bounds.width <= 0 or bounds.height <= 0:
            continue
        result.append({
            "x": round((rect.x0 - bounds.x0) / bounds.width, 6),
            "y": round((rect.y0 - bounds.y0) / bounds.height, 6),
            "width": round(rect.width / bounds.width, 6),
            "height": round(rect.height / bounds.height, 6),
        })
    return result


class WorkspaceIndex(VectorStore):
    """FAISS + BM25 index that always uses hybrid retrieval."""

    def __init__(self, directory: Path):
        self.backend = "faiss"
        self._store = FAISSVectorStore(
            index_path=str(directory / "index.faiss"),
            meta_path=str(directory / "chunks.json"),
        )
        self._store._index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self._bm25: BM25Index | None = None

    def select(self, predicate) -> "WorkspaceIndex":
        result = WorkspaceIndex(Path(self._store.index_path).parent)
        records = self._store.catalog()
        keep = [i for i, record in enumerate(records) if predicate(record)]
        if keep:
            vectors = self._store._index.reconstruct_n(0, self._store._index.ntotal)
            result._store._index.add(
                np.ascontiguousarray(vectors[keep], dtype=np.float32)
            )
            result._store._metadata = [dict(records[i]) for i in keep]
        return result

    def clone(self) -> "WorkspaceIndex":
        return self.select(lambda _: True)

    def query(
        self,
        query_text: str,
        top_k: int = TOP_K,
        score_threshold: float = 0.45,
        filter_by=None,
        *,
        expanded_queries: list[str] | None = None,
    ):
        if self.total_vectors == 0:
            return []
        from retrieval import v2_reranker
        from retrieval.v2_retrieval import fusion_mode, rrf_search

        with _MODEL_LOCK:
            self._last_v2_reranked = False
            use_v2_reranker = v2_reranker.enabled()
            v2_loaded = use_v2_reranker and v2_reranker.get_model() is not None
            reranking = False if use_v2_reranker else self._reranking_active()
            count = max(top_k, RERANK_CANDIDATES, HYBRID_CANDIDATES) if reranking else top_k
            if v2_loaded:
                count = max(top_k, v2_reranker.candidate_count())
            if fusion_mode() == "rrf":
                results = rrf_search(
                    self,
                    query_text,
                    expanded_queries,
                    count,
                    score_threshold,
                    filter_by,
                    embedder=embed_query,
                    expansion_weight=env_float("V2_QUERY_EXPANSION_WEIGHT", 1.0, 0.0, 2.0),
                )
            elif expanded_queries:
                results = self.expanded_hybrid_search(
                    query_text,
                    expanded_queries,
                    count,
                    score_threshold,
                    filter_by,
                    expansion_weight=env_float("V2_QUERY_EXPANSION_WEIGHT", 1.0, 0.0, 2.0),
                    embedder=embed_query,
                    alpha=env_float("V2_HYBRID_ALPHA", 0.8, 0.0, 1.0),
                )
            else:
                query_vector = np.asarray(embed_query(query_text), dtype=np.float32)
                results = self._hybrid_search(
                    query_text, query_vector, count, score_threshold, filter_by,
                    alpha=env_float("V2_HYBRID_ALPHA", 0.8, 0.0, 1.0),
                )
            if v2_loaded and results:
                results, self._last_v2_reranked = v2_reranker.rerank(query_text, results, top_k)
                return results[:top_k]
            if reranking and results:
                # The existing reranker records `score` as the dense score.
                dense_scores = {c.chunk_id: c.retrieval_score for c in results}
                for chunk in results:
                    chunk.score = chunk.retrieval_score
                results = self._rerank(query_text, results, top_k, RERANK_THRESHOLD)
                for chunk in results:
                    chunk.retrieval_score = dense_scores[chunk.chunk_id]
            return results[:top_k]

    @property
    def reranking_active(self) -> bool:
        from retrieval import v2_reranker

        if v2_reranker.enabled():
            return bool(getattr(self, "_last_v2_reranked", False))
        return super().reranking_active

    def save_to(self, directory: Path) -> None:
        bm25 = self._bm25_index()
        write_bytes(directory / "index.faiss", faiss.serialize_index(self._store._index).tobytes())
        write_json(directory / "chunks.json", self._store.catalog())
        write_json(
            directory / "bm25.json",
            {"ids": bm25._ids, "tokens": bm25._doc_tokens},
        )

    def load_from(self, directory: Path) -> None:
        raw = np.frombuffer((directory / "index.faiss").read_bytes(), dtype=np.uint8)
        index = faiss.deserialize_index(raw)
        records = read_json(directory / "chunks.json")
        lexical = read_json(directory / "bm25.json")
        ids = [r["chunk_id"] for r in records]
        if index.ntotal != len(records) or lexical["ids"] != ids:
            raise WorkspaceError(500, "Workspace index is inconsistent.")
        bm25 = BM25Index()
        bm25._ids = list(lexical["ids"])
        bm25._doc_tokens = [list(t) for t in lexical["tokens"]]
        bm25._reindex()
        self._store._index = index
        self._store._metadata = records
        self._bm25 = bm25


@dataclass
class WorkspaceState:
    info: dict
    index: WorkspaceIndex
    documents: dict[str, dict] = field(default_factory=dict)
    pages: dict[str, list[dict]] = field(default_factory=dict)
    pages_loaded: bool = False


class WorkspaceManager:
    """
    Each mutation writes a new immutable snapshot and then atomically switches
    workspace.json to it, keeping FAISS, BM25, and the manifest consistent.
    Intended for a single server process.
    """

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._guard = threading.RLock()
        self._locks: dict[str, threading.RLock] = {}
        self._cache: dict[str, WorkspaceState] = {}
        self._pending: dict[str, set[str]] = {}
        self._parse_cache: OrderedDict[tuple, ParsedDocument] = OrderedDict()
        self._parse_cache_lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

    def path(self, wid: str) -> Path:
        if not isinstance(wid, str) or not ID_RE.fullmatch(wid):
            raise WorkspaceError(404, "Workspace not found.")
        path = self.root / wid
        if path.resolve().parent != self.root or not (path / "workspace.json").is_file():
            raise WorkspaceError(404, "Workspace not found.")
        return path

    def lock(self, wid: str) -> threading.RLock:
        self.path(wid)
        with self._guard:
            return self._locks.setdefault(wid, threading.RLock())

    def create(self, name: str) -> dict:
        wid = uuid.uuid4().hex
        path = self.root / wid
        (path / "pdfs").mkdir(parents=True)
        info = {
            "id": wid,
            "name": name,
            "created_at": now(),
            "revision": None,
        }
        try:
            write_json(path / "workspace.json", info)
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
            raise
        return self.summary(wid)

    def _load(self, wid: str) -> WorkspaceState:
        path = self.path(wid)
        if wid in self._cache:
            return self._cache[wid]
        info = read_json(path / "workspace.json")
        index = WorkspaceIndex(path)
        state = WorkspaceState(info=info, index=index)
        revision = info.get("revision")
        if revision:
            if not ID_RE.fullmatch(revision):
                raise WorkspaceError(500, "Workspace metadata is invalid.")
            snapshot = path / "snapshots" / revision
            index.load_from(snapshot)
            state.documents = {d["id"]: d for d in read_json(snapshot / "manifest.json")}
            # pages.json holds full page text and is loaded only when a page
            # endpoint or a pages.json rewrite needs it.
            for record in index.catalog():
                if record.get("workspace_id") != wid or record.get("doc_id") not in state.documents:
                    raise WorkspaceError(500, "Workspace index contains invalid document records.")
        self._cache[wid] = state
        # Remove leftovers from an interrupted process.
        self._cleanup(wid, state)
        return state

    def _ensure_pages(self, wid: str, state: WorkspaceState) -> WorkspaceState:
        """Load pages.json into the cached workspace state if it is not already present."""
        if state.pages_loaded:
            return state
        revision = state.info.get("revision")
        if revision:
            if not ID_RE.fullmatch(revision):
                raise WorkspaceError(500, "Workspace metadata is invalid.")
            pages_path = self.path(wid) / "snapshots" / revision / "pages.json"
            if not pages_path.is_file():
                raise WorkspaceError(500, "Workspace pages are missing.")
            pages = read_json(pages_path)
            if not isinstance(pages, dict):
                raise WorkspaceError(500, "Workspace pages are invalid.")
            state.pages = pages
        else:
            state.pages = {}
        state.pages_loaded = True
        return state

    def _cleanup(self, wid: str, state: WorkspaceState) -> None:
        path = self.path(wid)
        current = state.info.get("revision")
        snapshots = path / "snapshots"
        if snapshots.exists():
            for child in snapshots.iterdir():
                if child.name != current and child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
        pending = self._pending.get(wid, set())
        for pdf in (path / "pdfs").glob("*.pdf"):
            if pdf.stem not in state.documents and pdf.name not in pending:
                try:
                    pdf.unlink()
                except OSError:
                    logger.warning("Could not remove unused PDF in workspace %s", wid)

    def _commit(
        self,
        wid: str,
        state: WorkspaceState,
        index: WorkspaceIndex,
        documents: dict[str, dict],
        pages: dict[str, list[dict]],
    ) -> WorkspaceState:
        path = self.path(wid)
        revision = uuid.uuid4().hex
        snapshot = path / "snapshots" / revision
        snapshot.mkdir(parents=True)
        info = {**state.info, "revision": revision}
        try:
            index.save_to(snapshot)
            write_json(snapshot / "manifest.json", list(documents.values()))
            write_json(snapshot / "pages.json", pages)
            write_json(path / "workspace.json", info)
        except Exception:
            shutil.rmtree(snapshot, ignore_errors=True)
            raise
        new_state = WorkspaceState(
            info=info, index=index, documents=documents, pages=pages, pages_loaded=True
        )
        self._cache[wid] = new_state
        self._cleanup(wid, new_state)
        return new_state

    def summary(self, wid: str) -> dict:
        with self.lock(wid):
            state = self._load(wid)
            return {
                "id": wid,
                "name": state.info["name"],
                "created_at": state.info["created_at"],
                "document_count": len(state.documents),
                "chunk_count": state.index.total_vectors,
            }

    def list_workspaces(self) -> list[dict]:
        result = []
        for child in self.root.iterdir():
            if child.is_dir() and ID_RE.fullmatch(child.name) and (child / "workspace.json").is_file():
                result.append(self.summary(child.name))
        return sorted(result, key=lambda w: w["created_at"])

    def list_documents(self, wid: str) -> list[dict]:
        with self.lock(wid):
            return [dict(d) for d in self._load(wid).documents.values()]

    def stage(self, wid: str, doc_id: str) -> Path:
        with self.lock(wid):
            self._load(wid)
            name = f"{doc_id}.pdf"
            self._pending.setdefault(wid, set()).add(name)
            return self.path(wid) / "pdfs" / name

    def discard(self, wid: str, doc_id: str) -> None:
        with self.lock(wid):
            self._pending.get(wid, set()).discard(f"{doc_id}.pdf")
            state = self._load(wid)
            if doc_id not in state.documents:
                try:
                    (self.path(wid) / "pdfs" / f"{doc_id}.pdf").unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove unused PDF in workspace %s", wid)

    # ── Jobs ────────────────────────────────────────────────────────────────

    def create_job(self, wid: str, uploads: list[dict]) -> dict:
        job = {
            "id": uuid.uuid4().hex,
            "workspace_id": wid,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "current_file": None,
            "total_files": len(uploads),
            "completed_files": 0,
            "documents": [],
            "duplicates": [],
            "errors": [],
        }
        with self._guard:
            # Bound memory by dropping the oldest finished jobs.
            finished = [
                k for k, v in self.jobs.items()
                if v["status"] not in ("queued", "running")
            ]
            for key in finished[: max(0, len(finished) - 99)]:
                del self.jobs[key]
            self.jobs[job["id"]] = job
        return self.get_job(wid, job["id"])

    def get_job(self, wid: str, job_id: str) -> dict:
        self.path(wid)
        with self._guard:
            job = self.jobs.get(job_id)
            if job is None or job["workspace_id"] != wid:
                raise WorkspaceError(404, "Indexing job not found.")
            return json.loads(json.dumps(job))

    def _update(self, job_id: str, **changes) -> None:
        with self._guard:
            self.jobs[job_id].update(changes)

    def _append(self, job_id: str, key: str, value: dict) -> None:
        with self._guard:
            self.jobs[job_id][key].append(value)

    def run_job(self, wid: str, job_id: str, uploads: list[dict]) -> dict:
        self._update(job_id, status="running")
        total = max(1, len(uploads))
        try:
            for i, upload in enumerate(uploads):
                doc_id = upload["id"]

                def report(stage: str, fraction: float, i=i) -> None:
                    self._update(
                        job_id,
                        stage=stage,
                        progress=int(100 * (i + fraction) / total),
                    )

                self._update(job_id, current_file=upload["filename"])
                try:
                    document, duplicate = self._index_upload(wid, upload, report)
                    if duplicate:
                        self._append(job_id, "duplicates", document)
                    else:
                        self._append(job_id, "documents", document)
                except WorkspaceError as exc:
                    self._append(job_id, "errors", {
                        "filename": upload["filename"],
                        "status": exc.status,
                        "detail": exc.message,
                    })
                except Exception as exc:
                    logger.error(
                        "Indexing failed in workspace %s (%s)", wid, type(exc).__name__
                    )
                    self._append(job_id, "errors", {
                        "filename": upload["filename"],
                        "status": 500,
                        "detail": "Indexing failed. Check that the local embedding model is available.",
                    })
                finally:
                    self.discard(wid, doc_id)
                self._update(job_id, completed_files=i + 1)
                report("indexed", 1.0)
        finally:
            for upload in uploads:
                self.discard(wid, upload["id"])

        with self._guard:
            job = self.jobs[job_id]
            if job["errors"]:
                status = (
                    "completed_with_errors"
                    if job["documents"] or job["duplicates"]
                    else "failed"
                )
            else:
                status = "completed"
            job.update(status=status, stage="done", progress=100, current_file=None)
        return self.get_job(wid, job_id)

    def _duplicate(self, state: WorkspaceState, file_hash: str) -> dict | None:
        for document in state.documents.values():
            if document["file_hash"] == file_hash:
                return dict(document)
        return None

    def _cached_parse(self, key: tuple) -> ParsedDocument | None:
        with self._parse_cache_lock:
            parsed = self._parse_cache.get(key)
            if parsed is None:
                return None
            self._parse_cache.move_to_end(key)
            return parsed

    def _store_parse(self, key: tuple, parsed: ParsedDocument) -> None:
        with self._parse_cache_lock:
            self._parse_cache[key] = parsed
            self._parse_cache.move_to_end(key)
            while len(self._parse_cache) > PARSE_CACHE_LIMIT:
                self._parse_cache.popitem(last=False)

    def _parse_upload(self, path: Path, filename: str, file_hash: str) -> ParsedDocument:
        """Return a raw parse of these bytes, reusing a still-valid cached parse."""
        key = parse_cache_key(file_hash, extract_images=False)
        cached = self._cached_parse(key)
        if cached is not None:
            return clone_parsed_document(cached, path, filename)
        parsed = parse_document(path, extract_images=False)
        self._store_parse(key, clone_parsed_document(parsed, path, filename))
        return parsed

    def _index_upload(self, wid: str, upload: dict, report) -> tuple[dict, bool]:
        doc_id = upload["id"]
        filename = upload["filename"]
        path = self.path(wid) / "pdfs" / f"{doc_id}.pdf"

        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        file_hash = hasher.hexdigest()

        with self.lock(wid):
            duplicate = self._duplicate(self._load(wid), file_hash)
            if duplicate:
                return duplicate, True

        report("parsing", 0.1)
        with _MODEL_LOCK:
            try:
                with open(path, "rb") as handle:
                    head = handle.read(1024)
                if b"%PDF-" not in head:
                    raise WorkspaceError(422, "Uploaded file is not a valid PDF.")
                try:
                    with pymupdf.open(str(path)) as pdf:
                        if pdf.needs_pass or pdf.is_encrypted:
                            raise WorkspaceError(422, "PDF is encrypted or password-protected.")
                        if pdf.page_count > MAX_PDF_PAGES:
                            raise WorkspaceError(
                                413, f"Document exceeds the {MAX_PDF_PAGES}-page limit."
                            )
                except WorkspaceError:
                    raise
                except Exception:
                    raise WorkspaceError(422, "PDF is corrupted or unreadable.") from None

                parsed = self._parse_upload(path, filename, file_hash)
                report("chunking", 0.35)
                chunks = chunk_document(parsed)
            except (DocumentParseError, UnsupportedFileTypeError, OCREngineError) as exc:
                reason = (getattr(exc, "details", {}) or {}).get("reason")
                messages = {
                    "encrypted": "PDF is encrypted or password-protected.",
                    "not_pdf": "Uploaded file is not a valid PDF.",
                    "corrupt": "PDF is corrupted or unreadable.",
                }
                raise WorkspaceError(
                    422, messages.get(reason, "Could not extract text from this PDF.")
                ) from None

        if not chunks:
            if parsed.doc_metadata.get("ocr_unavailable"):
                raise WorkspaceError(
                    422,
                    "Document produced zero chunks and no OCR engine is available. "
                    "Install Tesseract or EasyOCR, or upload a text PDF.",
                )
            raise WorkspaceError(422, "Document produced zero chunks. It may be empty or image-only.")

        for chunk in chunks:
            page = chunk.metadata.get("page_number")
            chunk.chunk_id = f"{doc_id}_p{page}_{chunk.metadata.get('chunk_index', 0)}"
            chunk.metadata.update({
                "chunk_id": chunk.chunk_id,
                "source": filename,
                "doc_id": doc_id,
                "workspace_id": wid,
                "file_hash": file_hash,
                "pipeline_version": PIPELINE_VERSION,
            })

        vectors = []
        batch_size = 16
        for start in range(0, len(chunks), batch_size):
            report("embedding", 0.4 + 0.5 * start / len(chunks))
            with _MODEL_LOCK:
                vectors.append(np.asarray(
                    embed_chunks(chunks[start:start + batch_size], show_progress=False),
                    dtype=np.float32,
                ))
        matrix = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)

        report("saving", 0.92)
        document = {
            "id": doc_id,
            "workspace_id": wid,
            "filename": filename,
            "file_hash": file_hash,
            "size_bytes": path.stat().st_size,
            "total_pages": parsed.total_pages,
            "total_chunks": len(chunks),
            "ocr_pages": parsed.doc_metadata.get("ocr_pages", 0),
            "created_at": now(),
            "pipeline_version": PIPELINE_VERSION,
        }
        page_records = [
            {
                "page_number": page.page_number,
                "text": page.normalized_text,
                "raw_text": page.raw_text,
                "ocr_engine": page.metadata.get("ocr_engine"),
                "ocr_confidence": page.metadata.get("ocr_confidence"),
            }
            for page in parsed.pages
        ]

        with self.lock(wid):
            state = self._load(wid)
            duplicate = self._duplicate(state, file_hash)
            if duplicate:
                return duplicate, True
            self._ensure_pages(wid, state)
            index = state.index.clone()
            index._store.add(chunks, matrix)
            documents = {**state.documents, doc_id: document}
            pages = {**state.pages, doc_id: page_records}
            self._commit(wid, state, index, documents, pages)
            self._pending.get(wid, set()).discard(path.name)
        return dict(document), False

    def _document(self, wid: str, state: WorkspaceState, doc_id: str) -> dict:
        document = state.documents.get(doc_id)
        if (
            not isinstance(doc_id, str)
            or not ID_RE.fullmatch(doc_id)
            or document is None
            or document.get("workspace_id") != wid
        ):
            raise WorkspaceError(404, "Document not found.")
        return document

    def _page(self, wid: str, state: WorkspaceState, doc_id: str, page_num: int) -> tuple[dict, dict]:
        document = self._document(wid, state, doc_id)
        if page_num < 1 or page_num > document["total_pages"]:
            raise WorkspaceError(404, "Page not found.")
        for page in state.pages.get(doc_id, []):
            if page.get("page_number") == page_num:
                return document, page
        raise WorkspaceError(404, "Page not found.")

    def list_pages(self, wid: str, doc_id: str) -> dict:
        with self.lock(wid):
            state = self._ensure_pages(wid, self._load(wid))
            document = self._document(wid, state, doc_id)
            pages = [page_quality(p) for p in state.pages.get(doc_id, [])]
            return {
                "workspace_id": wid,
                "doc_id": doc_id,
                "filename": document["filename"],
                "total_pages": document["total_pages"],
                "flagged_count": sum(1 for p in pages if p["needs_review"]),
                "pages": pages,
            }

    def get_page(
        self,
        wid: str,
        doc_id: str,
        page_num: int,
        *,
        include_image: bool = True,
        chunk_id: str | None = None,
        raw_image: bool = False,
        include_highlights: bool = False,
    ):
        with self.lock(wid):
            state = self._ensure_pages(wid, self._load(wid))
            document, page = self._page(wid, state, doc_id, page_num)
            result = {
                "workspace_id": wid,
                "doc_id": doc_id,
                "filename": document["filename"],
                "total_pages": document["total_pages"],
                **page_quality(page),
                "text": page.get("text", ""),
                "edit_text": page.get("raw_text", page.get("text", "")) or "",
            }
            passage = ""
            if chunk_id is not None:
                chunk = next(
                    (
                        r for r in state.index.catalog()
                        if r.get("workspace_id") == wid
                        and r.get("doc_id") == doc_id
                        and r.get("page_number") == page_num
                        and r.get("chunk_id") == chunk_id
                    ),
                    None,
                )
                if chunk is not None:
                    passage = chunk.get("text", "")
            # format=text skips rendering; format=meta still needs highlights.
            if not include_image and not raw_image and not include_highlights:
                return result

            directory = (self.path(wid) / "pdfs").resolve()
            path = (directory / f"{doc_id}.pdf").resolve()
            if path.parent != directory or not path.is_file():
                raise WorkspaceError(404, "Original PDF not found.")
            with _MODEL_LOCK:
                try:
                    with pymupdf.open(str(path)) as pdf:
                        if page_num > pdf.page_count:
                            raise WorkspaceError(404, "Page not found.")
                        pdf_page = pdf.load_page(page_num - 1)
                        width, height = pdf_page.rect.width, pdf_page.rect.height
                        if width <= 0 or height <= 0:
                            raise ValueError("Invalid page dimensions.")
                        # Keep rendering memory bounded for unusually large pages.
                        zoom = min(1.6, 2000.0 / max(width, height))
                        pixmap = pdf_page.get_pixmap(
                            matrix=pymupdf.Matrix(zoom, zoom),
                            colorspace=pymupdf.csRGB,
                            alpha=False,
                        )
                        png = pixmap.tobytes("png") if include_image or raw_image else b""
                        highlights = passage_highlights(pdf_page, passage)
                except WorkspaceError:
                    raise
                except Exception:
                    logger.error("Could not render page in workspace %s", wid)
                    raise WorkspaceError(422, "Could not render this PDF page.") from None
            if raw_image:
                return png
            result.update({
                "image_width": pixmap.width,
                "image_height": pixmap.height,
                "highlights": highlights,
            })
            if include_image:
                result["image"] = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            return result

    def update_page(self, wid: str, doc_id: str, page_num: int, text: str) -> dict:
        with self.lock(wid):
            state = self._ensure_pages(wid, self._load(wid))
            document, original = self._page(wid, state, doc_id, page_num)
            document = dict(document)
            original = dict(original)

        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise WorkspaceError(422, "Page text contains invalid Unicode characters.") from None

        # Preserve the spelling and script chosen by the reviewer.
        normalized = normalize(text, transliterate=False)
        parsed = ParsedPage(
            page_number=page_num,
            raw_text=text,
            normalized_text=normalized,
            images=[],
            metadata={
                "source": document["filename"],
                "page_number": page_num,
                "total_pages": document["total_pages"],
                "has_images": False,
                "ocr_engine": original.get("ocr_engine"),
                "ocr_confidence": original.get("ocr_confidence"),
                "edited": True,
            },
        )
        with _MODEL_LOCK:
            chunks = chunk_page(parsed, source_name=document["filename"])
            if normalized and not chunks:
                raise WorkspaceError(422, "Page text must contain readable words.")
            batches = [
                np.asarray(
                    embed_chunks(chunks[start:start + 16], show_progress=False),
                    dtype=np.float32,
                )
                for start in range(0, len(chunks), 16)
            ]

        for i, chunk in enumerate(chunks):
            chunk.chunk_id = f"{doc_id}_p{page_num}_{i}"
            chunk.metadata.update({
                "chunk_id": chunk.chunk_id,
                "source": document["filename"],
                "doc_id": doc_id,
                "workspace_id": wid,
                "file_hash": document["file_hash"],
                "pipeline_version": document.get("pipeline_version", PIPELINE_VERSION),
            })

        with self.lock(wid):
            state = self._ensure_pages(wid, self._load(wid))
            document, current = self._page(wid, state, doc_id, page_num)
            if current != original:
                raise WorkspaceError(409, "This page changed while saving. Reload it and try again.")

            def is_target(record: dict) -> bool:
                return (
                    record.get("workspace_id") == wid
                    and record.get("doc_id") == doc_id
                    and record.get("page_number") == page_num
                )

            index = state.index.select(lambda r: not is_target(r))
            if chunks:
                matrix = np.ascontiguousarray(np.vstack(batches), dtype=np.float32)
                index._store.add(chunks, matrix)
            index._bm25 = None

            updated = {
                **current,
                "text": normalized,
                "raw_text": text.strip(),
                "edited": True,
                "edited_at": now(),
            }
            doc_pages = [
                updated if p.get("page_number") == page_num else p
                for p in state.pages[doc_id]
            ]
            updated_document = {
                **document,
                "total_chunks": sum(
                    1 for r in index.catalog()
                    if r.get("workspace_id") == wid and r.get("doc_id") == doc_id
                ),
            }
            self._commit(
                wid,
                state,
                index,
                {**state.documents, doc_id: updated_document},
                {**state.pages, doc_id: doc_pages},
            )
            return {
                "workspace_id": wid,
                "doc_id": doc_id,
                "filename": document["filename"],
                "total_pages": document["total_pages"],
                **page_quality(updated),
                "text": updated["text"],
                "edit_text": updated["raw_text"],
                "chunk_count": len(chunks),
                "document": dict(updated_document),
            }

    def delete_document(self, wid: str, doc_id: str) -> dict:
        with self.lock(wid):
            state = self._ensure_pages(wid, self._load(wid))
            if doc_id not in state.documents:
                raise WorkspaceError(404, "Document not found.")
            index = state.index.select(lambda r: r.get("doc_id") != doc_id)
            removed = state.index.total_vectors - index.total_vectors
            documents = {k: v for k, v in state.documents.items() if k != doc_id}
            pages = {k: v for k, v in state.pages.items() if k != doc_id}
            self._commit(wid, state, index, documents, pages)
            return {"status": "deleted", "id": doc_id, "removed_chunks": removed}

    def resolve_documents(self, state: WorkspaceState, doc_ids: list[str] | None) -> list[str]:
        if doc_ids is None:
            return list(state.documents)
        selected = list(dict.fromkeys(doc_ids))
        if not selected:
            raise WorkspaceError(400, "Select at least one document.")
        if any(doc_id not in state.documents for doc_id in selected):
            raise WorkspaceError(404, "One or more documents were not found in this workspace.")
        return selected

    def retrieve(
        self,
        wid: str,
        query: str,
        doc_ids: list[str] | None,
        top_k: int,
        threshold: float,
        *,
        original_query: str | None = None,
        expansion_model: str | None = None,
        expand: bool = False,
        expansion_info: dict | None = None,
    ):
        with self.lock(wid):
            state = self._load(wid)
            selected = self.resolve_documents(state, doc_ids)
            if not selected:
                raise WorkspaceError(409, "This workspace is empty. Upload a PDF first.")
            allowed = set(selected)
            # Filter before ranking so unselected documents cannot consume candidates.
            index = state.index.select(
                lambda r: r.get("workspace_id") == wid and r.get("doc_id") in allowed
            )
        expanded = []
        if expand and index.total_vectors:
            expansion = expand_query(
                query, original_query=original_query, model=expansion_model
            )
            expanded = expansion.queries
            if expansion_info is not None:
                expansion_info.update(method=expansion.method, queries=list(expanded))
        chunks = self._search(index, query, top_k, threshold, expanded)
        # Rule-based Tenglish transliteration turns English keywords into
        # approximate Telugu ("startup" → "స్తర్తుప్"). Against an English
        # document that drops cosine scores below the gate and yields 0 hits,
        # even when the original Latin query ranks the right passages.
        raw = (original_query or query).strip()
        if not chunks and raw and is_tenglish_query(raw):
            latin = latin_tenglish_query(raw)
            if (
                latin
                and latin.casefold() != query.casefold()
                and latin_tenglish_supported(index.catalog(), raw)
            ):
                extra = [
                    variant for variant in [query, *expanded]
                    if variant.strip() and variant.strip().casefold() != latin.casefold()
                ]
                chunks = self._search(index, latin, top_k, threshold, extra)
        chunks = [
            c for c in chunks
            if c.metadata.get("workspace_id") == wid and c.metadata.get("doc_id") in allowed
        ]
        chunks = _drop_unsupported_ood(raw or query, chunks)
        return chunks, selected, index.reranking_active

    @staticmethod
    def _search(index, query: str, top_k: int, threshold: float, expanded: list[str]):
        if expanded:
            return index.query(
                query, top_k=top_k, score_threshold=threshold, expanded_queries=expanded
            )
        return index.query(query, top_k=top_k, score_threshold=threshold)

    def ensure_documents(self, wid: str, doc_ids: list[str]) -> None:
        with self.lock(wid):
            state = self._load(wid)
            if any(doc_id not in state.documents for doc_id in doc_ids):
                raise WorkspaceError(
                    409, "A document was deleted while answering. Please ask again."
                )
