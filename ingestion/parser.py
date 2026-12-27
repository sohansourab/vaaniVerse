import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF (the `fitz` name is a deprecated alias)
from PIL import Image

from core import config
from core.exceptions import DocumentParseError, OCREngineError, UnsupportedFileTypeError
from ingestion.normalizer import normalize
from ingestion.ocr import (
    OCRResult,
    ocr_image,
    resolve_engine,
    resolve_ocr_workers,
)

SUPPORTED_EXTENSIONS = {".pdf"}

# Bumped whenever parsing/OCR behavior changes in a way that should rebuild
# already-indexed sources even when their file bytes are unchanged.
PIPELINE_VERSION = "legacy-font-ocr-v1"

# Optional explicit worker override; when None, resolve_ocr_workers() reads
# config/env (default 2). Kept as a module attribute so callers can override it.
OCR_WORKERS: int | None = None


@dataclass
class ParsedPage:
    page_number: int          # 1-indexed
    raw_text: str             # text as extracted by PyMuPDF
    normalized_text: str      # Unicode-normalized, transliteration-applied
    images: list[dict]        # list of {"bbox": Rect, "image": PIL.Image}
    metadata: dict            # source file, page count, etc.


@dataclass
class ParsedDocument:
    source_path: str
    total_pages: int
    pages: list[ParsedPage] = field(default_factory=list)
    doc_metadata: dict       = field(default_factory=dict)


def _extract_images_from_page(page: fitz.Page, doc: fitz.Document) -> list[dict]:
    """
    Extracts embedded images from a PyMuPDF page.
    Returns a list of dicts containing the bounding box and PIL Image object.
    Skips images smaller than 50x50px (decorative rules / borders).
    """
    images = []
    for img_info in page.get_images(full=True):
        xref = img_info[0]
        try:
            base_image  = doc.extract_image(xref)
            image_bytes = base_image["image"]
            pil_image   = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            width, height = pil_image.size
            if width < 50 or height < 50:
                continue

            # Locate bounding box of this image on the page
            bbox = None
            for item in page.get_image_info(full=True):
                if item.get("xref") == xref:
                    bbox = item.get("bbox")
                    break

            images.append({
                "xref":   xref,
                "bbox":   bbox,
                "width":  width,
                "height": height,
                "image":  pil_image,
            })
        except Exception:
            # Non-fatal: skip corrupt or unreadable image xrefs
            continue

    return images


def _extract_text_from_page(page: fitz.Page) -> str:
    """
    Extracts text using PyMuPDF's 'text' mode.
    Falls back to 'blocks' mode if standard extraction yields empty string
    (common in scanned PDFs with embedded OCR layers).
    """
    text = (page.get_text("text") or "").strip()

    if not text:
        blocks = page.get_text("blocks") or []
        text = "\n".join(
            b[4].strip() for b in blocks if isinstance(b[4], str) and b[4].strip()
        )

    return text.strip()


# Legacy non-Unicode Telugu PDF fonts often extract as Latin-1/math symbol
# mojibake (e.g. "eTqdüT‡ m≥T¢ nD>∑TqT?"). These page-level heuristics flag a
# corrupted text layer so the existing OCR fallback can recover the real text.
_MOJIBAKE_CHARS = frozenset(
    "ü‡≥¢∑ª˚μ∏£¥§¶\\|~≠≤∞∆Ω"
)
_INTERLEAVED_SUSPICIOUS_PUNCT = re.compile(
    r"(?<=[A-Za-z0-9\u0C00-\u0C7F])"
    r"[<>&=%?@#^*_~\\|+]"
    r"(?=[A-Za-z0-9\u0C00-\u0C7F])"
)
_MOJIBAKE_RATIO_THRESHOLD = 0.08
_MIXED_TELUGU_CORRUPTION_THRESHOLD = 0.04


def _is_mojibake_char(ch: str) -> bool:
    """Whether ``ch`` is typical Latin-1/math/Greek mojibake from legacy fonts."""
    if ch in _MOJIBAKE_CHARS:
        return True
    code = ord(ch)
    return (
        0x00A1 <= code <= 0x00FF   # Latin-1 Supplement letters/symbols
        or 0x0370 <= code <= 0x03FF  # Greek symbols (μ, Ω, ...)
        or 0x2200 <= code <= 0x22FF  # mathematical operators (∑, ≥, ∞, ...)
    )


def _looks_like_corrupted_text(text: str) -> bool:
    """
    Lightweight heuristic for legacy non-Unicode font mojibake.

    Flags text with a high ratio of Latin-1/symbol/math characters typical of
    garbled Telugu extractions, unexpected punctuation interleaved inside words,
    or Telugu Unicode mixed with Latin-1/symbol corruption.
    """
    if not text:
        return False
    compact = "".join(text.split())
    if not compact:
        return False

    suspicious = 0
    telugu_chars = 0
    for ch in compact:
        code = ord(ch)
        if 0x0C00 <= code <= 0x0C7F:
            telugu_chars += 1
        elif _is_mojibake_char(ch):
            suspicious += 1

    suspicious += len(_INTERLEAVED_SUSPICIOUS_PUNCT.findall(text))
    total = len(compact)
    if suspicious and (suspicious / total) >= _MOJIBAKE_RATIO_THRESHOLD:
        return True
    if (
        telugu_chars >= 2
        and suspicious >= 2
        and (suspicious / total) >= _MIXED_TELUGU_CORRUPTION_THRESHOLD
    ):
        return True
    return False


def _page_to_image(page: fitz.Page, dpi: int) -> Image.Image:
    """
    Rasterize a page to a PIL image for OCR.

    PyMuPDF hands back raw pixel samples, so the array is wrapped rather than
    encoded — no temporary file is ever written.
    """
    zoom   = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def _validate_pdf_bytes(path: Path) -> None:
    """
    Reject non-PDF / empty uploads before PyMuPDF tries to repair or guess.

    The PDF spec allows the ``%PDF-`` header to appear within the first 1024
    bytes (some real-world files prepend a BOM or junk), so search that window
    rather than demanding byte zero.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(1024)
    except OSError as exc:
        raise DocumentParseError(
            f"Could not read document: {path.name}",
            details={"error": str(exc), "path": str(path), "reason": "io_error"},
        ) from exc

    if not head or b"%PDF-" not in head:
        raise DocumentParseError(
            f"File is not a valid PDF: {path.name}",
            details={"path": str(path), "reason": "not_pdf"},
        )


def _ocr_worker_count() -> int:
    """Bounded OCR concurrency, configurable via OCR_WORKERS (default 2)."""
    if OCR_WORKERS is not None:
        try:
            return max(1, int(OCR_WORKERS))
        except (TypeError, ValueError):
            pass
    return resolve_ocr_workers()


def parse_document(
    file_path: str | Path,
    extract_images: bool = True,
    ocr: bool | None = None,
) -> ParsedDocument:
    """
    Entry point for the ingestion parser.

    Args:
        file_path:       Absolute or relative path to a PDF file.
        extract_images:  Whether to extract embedded images per page.
        ocr:             OCR policy for pages with no usable text layer.
                           None (default) — follow ``config.OCR_ENABLED``; if no
                             engine is installed, degrade instead of failing.
                           True  — require OCR; raise when no engine is usable.
                           False — never OCR.

    Returns:
        ParsedDocument containing all pages with text and image data.

    Raises:
        UnsupportedFileTypeError: If the file is not a supported type.
        DocumentParseError:       If the file is corrupt, encrypted, non-PDF,
                                  or PyMuPDF cannot read it.
        OCREngineError:           If ``ocr=True`` and no engine is usable.
    """
    path = Path(file_path)

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"File type '{path.suffix}' is not supported.",
            details={"supported": list(SUPPORTED_EXTENSIONS), "received": path.suffix},
        )

    if not path.exists():
        raise DocumentParseError(
            f"File not found: {path}",
            details={"path": str(path), "reason": "not_found"},
        )

    _validate_pdf_bytes(path)

    doc = None
    try:
        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise DocumentParseError(
                f"PyMuPDF failed to open document: {path.name}",
                details={"error": str(exc), "path": str(path), "reason": "corrupt"},
            ) from exc

        try:
            if not getattr(doc, "is_pdf", True):
                raise DocumentParseError(
                    f"File is not a valid PDF: {path.name}",
                    details={"path": str(path), "reason": "not_pdf"},
                )
            if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
                raise DocumentParseError(
                    f"PDF is encrypted or password-protected: {path.name}",
                    details={"path": str(path), "reason": "encrypted"},
                )
            page_count = doc.page_count
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"PyMuPDF failed to read document: {path.name}",
                details={"error": str(exc), "path": str(path), "reason": "corrupt"},
            ) from exc

        if page_count <= 0:
            raise DocumentParseError(
                f"PDF contains no pages: {path.name}",
                details={"path": str(path), "reason": "corrupt"},
            )

        try:
            pdf_metadata = doc.metadata or {}
        except Exception as exc:
            raise DocumentParseError(
                f"PyMuPDF failed to read metadata: {path.name}",
                details={"error": str(exc), "path": str(path), "reason": "corrupt"},
            ) from exc

        doc_metadata = {
            "source":       path.name,
            "total_pages":  page_count,
            "pdf_metadata": pdf_metadata,   # author, title, subject, etc.
        }

        parsed_doc = ParsedDocument(
            source_path  = str(path),
            total_pages  = page_count,
            doc_metadata = doc_metadata,
        )

        # Resolve OCR once per document — probing an engine imports torch, so
        # this must not happen inside the page loop.
        ocr_requested   = config.OCR_ENABLED if ocr is None else ocr
        ocr_engine: str | None     = None
        ocr_unavailable: str | None = None
        if ocr_requested:
            try:
                ocr_engine = resolve_engine(config.OCR_ENGINE)
            except OCREngineError as exc:
                if ocr is True:
                    raise
                # Default policy: a missing engine must not break ingestion of
                # text PDFs. Record why, then carry on with the text layer alone.
                ocr_requested   = False
                ocr_unavailable = f"{exc.message} {exc.details}"

        # First pass: extract the digital text layer and embedded images, and
        # mark only the pages whose text is too sparse and therefore need OCR.
        # This keeps OCR strictly per-page: clean digital pages in a mixed
        # document never touch the OCR engine.
        records: list[dict] = []
        ocr_candidates: list[dict] = []

        for page_index in range(page_count):
            try:
                page = doc[page_index]
            except Exception as exc:
                raise DocumentParseError(
                    f"Failed to load page {page_index + 1} from {path.name}.",
                    details={
                        "page": page_index + 1,
                        "error": str(exc),
                        "reason": "corrupt",
                    },
                ) from exc

            raw_text = _extract_text_from_page(page)
            corrupted_text = _looks_like_corrupted_text(raw_text)
            images = _extract_images_from_page(page, doc) if extract_images else []
            record = {
                "page_index":       page_index,
                "raw_text":         raw_text,
                "text_corrupted":   corrupted_text,
                "images":           images,
                "ocr_result":       None,
            }
            records.append(record)

            # A page with no text layer is a scan. A page with a *vestigial*
            # one — a stray page number — is also a scan, which is why this is
            # a character threshold and not a truthiness check. Legacy
            # non-Unicode fonts can also yield long mojibake text that must be
            # recovered through OCR rather than indexed as-is.
            if ocr_requested and (
                corrupted_text or len(raw_text) < config.OCR_MIN_CHARS
            ):
                ocr_candidates.append(record)

        ocr_pages = 0

        if ocr_candidates:
            workers = _ocr_worker_count()
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="vaaniverse-ocr"
            ) as pool:
                # Rasterise on the calling thread (PyMuPDF is not thread-safe)
                # and submit OCR in bounded windows so at most `workers`
                # page-sized bitmaps are alive at a time.
                for start in range(0, len(ocr_candidates), workers):
                    batch = ocr_candidates[start:start + workers]
                    submitted = []
                    for record in batch:
                        page_index = record["page_index"]
                        try:
                            page = doc[page_index]
                            image = _page_to_image(page, config.OCR_DPI)
                        except Exception as exc:
                            raise DocumentParseError(
                                f"Failed to rasterize page {page_index + 1} "
                                f"from {path.name}.",
                                details={
                                    "page": page_index + 1,
                                    "error": str(exc),
                                    "reason": "corrupt",
                                },
                            ) from exc
                        future = pool.submit(
                            ocr_image,
                            image,
                            engine=ocr_engine,
                            lang=config.OCR_LANG,
                        )
                        submitted.append((future, record))

                    for future, record in submitted:
                        result = future.result()
                        record["ocr_result"] = result
                        if result is not None and result.text and result.text.strip():
                            record["raw_text"] = result.text.strip()
                            ocr_pages += 1
                        elif record.get("text_corrupted"):
                            # Never silently index a known-garbled text layer.
                            record["raw_text"] = ""

        for record in records:
            page_index = record["page_index"]
            raw_text = record["raw_text"]
            ocr_result: OCRResult | None = record["ocr_result"]
            images = record["images"]
            normalized_text = normalize(raw_text, transliterate=True)

            parsed_doc.pages.append(
                ParsedPage(
                    page_number     = page_index + 1,
                    raw_text        = raw_text,
                    normalized_text = normalized_text,
                    images          = images,
                    metadata        = {
                        "source":         path.name,
                        "page_number":    page_index + 1,
                        "total_pages":    page_count,
                        "has_images":     len(images) > 0,
                        "ocr_engine":     ocr_result.engine if ocr_result else None,
                        "ocr_confidence": ocr_result.mean_confidence if ocr_result else None,
                    },
                )
            )

        doc_metadata["ocr_engine"]      = ocr_engine
        doc_metadata["ocr_pages"]       = ocr_pages
        doc_metadata["ocr_unavailable"] = ocr_unavailable

        return parsed_doc
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass