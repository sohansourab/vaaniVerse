# VāṇiVerse v2 Roadmap

V2 is developed on the `v2` branch, based on `main` at `9a36cff`. The existing Gradio deployment in root `app.py`, the legacy API in `api/main.py`, and the Streamlit UI in `frontend/app.py` remain unchanged. V2 runs locally first.

## Phase 1 — Private Document Workspaces & Document Management

**Status: implemented.**

- `backend/workspaces.py`: persistent isolated storage under `workspaces/<workspace_id>/`. Each workspace has original PDFs in `pdfs/` and immutable snapshots containing `index.faiss`, `chunks.json`, `bm25.json`, `manifest.json`, and extracted page text in `pages.json`. `workspace.json` atomically points to the current snapshot.
- `backend/main.py`: FastAPI endpoints for creating and listing workspaces, uploading multiple PDFs, polling indexing progress, listing and deleting documents, and asking questions restricted to selected documents.
- Reused ingestion: `ingestion/parser.py`, `ingestion/chunker.py`, `ingestion/normalizer.py`, and `ingestion/ocr.py`.
- Reused retrieval: `retrieval/embeddings.py` (BAAI/bge-m3), `retrieval/vector_store.py` (FAISS), and `retrieval/hybrid.py` (BM25 and RRF). V2 enables hybrid retrieval by default.
- Reused reasoning: `reasoning/prompter.py`, `reasoning/generator.py`, and `reasoning/verify.py`. Ollama is the default. An optional per-request Groq key enables fallback; the key is never stored or logged.
- `frontend-v2/`: React + Vite conversational UI with workspace switching, document selection, upload progress, citations, and a collapsible passage viewer.
- `tests/test_workspaces.py`: isolation, filtering, deletion, persistence, upload validation, and provider tests.

Workspaces separate local collections. The local server is intended for a single user and binds to `127.0.0.1`; setting `VANIVERSE_API_KEY` requires that key for all v2 API requests.

## Phase 2 — Better Retrieval

**Status: planned.**

- Add bilingual Telugu ↔ English query expansion and Tenglish normalization in a new `retrieval/query_expansion.py`, building on `ingestion/normalizer.py`.
- Connect expansion to `WorkspaceIndex.query()` in `backend/workspaces.py`, preserving workspace and document filters.
- Tune `retrieval/reranker.py` and the retrieval settings in `core/config.py`.
- Benchmark against the 53 queries in `eval/gold_qa.jsonl` using `eval/run_eval.py`, `scripts/benchmark_retrieval.py`, `scripts/measure_reranker.py`, and `scripts/calibrate_threshold.py`.
- Compare with the recorded baseline of approximately 43% recall@5 (0.4324 in `README.md`) and record actual overall and per-language results in `docs/EVALUATION.md`.

## Phase 3 — Interactive Source Viewer & OCR Review

**Status: planned.**

- Add `GET /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` to `backend/main.py`, rendering the stored PDF with PyMuPDF and returning or overlaying highlights for cited passages.
- Extend the right drawer in `frontend-v2/src/App.jsx` to open the exact PDF page and highlight the supporting passage.
- Use the page text and OCR confidence already saved in each workspace snapshot, together with `ingestion/ocr.py` and `ingestion/parser.py`, to flag low-confidence or garbled pages.
- Add `PATCH /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` to save corrected text and re-index only that page through `ingestion/chunker.py` (`chunk_page`) and `backend/workspaces.py`.
- Extend `tests/test_workspaces.py` to cover page rendering, corrections, and cross-workspace access.

## Phase 4 — Offline Power Features

**Status: planned.** Phase 1 already provides read-only Ollama detection at `GET /api/ollama/status`.

- Add `POST /api/ollama/pull` to `backend/main.py`, streaming download progress for recommended models such as `qwen2.5:7b` or `gemma2:9b`, and enable the download control in `frontend-v2/src/App.jsx`.
- Add an optional `backend/speech.py` adapter for [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), using its quantized INT4 Zipformer packs and built-in Silero VAD. The backend must start when the optional native dependencies are missing.
- Check which Telugu, Hindi, Tamil, Kannada, and English packs are available and download only the required ones.
- Add `POST /api/transcribe`, accepting audio and an explicit user-selected language code, and connect it to the microphone control in `frontend-v2/src/App.jsx`.

## Future Backlog

These features are outside the current implementation:

- Read-aloud text-to-speech.
- Study tools: summaries, quizzes, flashcards, and glossaries.
- Additional Indic languages.
- Heritage manuscript mode.
