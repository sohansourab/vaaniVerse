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

**Status: implemented.** Query expansion is in `retrieval/query_expansion.py`, multi-query fusion is in `retrieval/hybrid.py` and `retrieval/vector_store.py`, and `eval/run_v2_eval.py` benchmarks the v2 retriever. Results are recorded in `docs/EVALUATION.md`.

- Bilingual Telugu ↔ English query expansion and Tenglish normalization use local Ollama, with a deterministic fallback.
- `WorkspaceIndex.query()` in `backend/workspaces.py` fuses original and expanded queries while preserving workspace and document filters.
- V2 hybrid retrieval uses `V2_HYBRID_ALPHA=0.8`. The optional cross-encoder remains disabled by default.
- The 53 queries in `eval/gold_qa.jsonl` were benchmarked before and after the change.

## Phase 3 — Interactive Source Viewer & OCR Review

**Status: implemented.** The right drawer renders original PDF pages with cited-passage highlights and supports inline OCR correction and page-level re-indexing.

- Add `GET /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` to `backend/main.py`, rendering the stored PDF with PyMuPDF and returning or overlaying highlights for cited passages.
- Extend the right drawer in `frontend-v2/src/App.jsx` to open the exact PDF page and highlight the supporting passage.
- Use the page text and OCR confidence already saved in each workspace snapshot, together with `ingestion/ocr.py` and `ingestion/parser.py`, to flag low-confidence or garbled pages.
- Add `PATCH /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` to save corrected text and re-index only that page through `ingestion/chunker.py` (`chunk_page`) and `backend/workspaces.py`.
- Extend `tests/test_workspaces.py` to cover page rendering, corrections, and cross-workspace access.

## Phase 4 — Offline Power Features

**Status: implemented.**

- `GET /api/ollama/status` reports local Ollama availability and installed models. `POST /api/ollama/pull` in `backend/main.py` streams download progress to the left sidebar for models such as `qwen3.5:4b` and `qwen2.5:7b`.
- The optional `backend/asr.py` adapter uses [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), with quantized INT4 Zipformer packs and Silero VAD. The backend starts when the optional native dependencies are missing.
- Telugu, Tamil, Kannada, and Malayalam use `ta-te-kn-ml`; English uses `en-ru-uk` or another English pack; Hindi uses `hi-mr-ur`. Packs are installed manually and never downloaded automatically.
- `POST /api/transcribe` accepts audio and an explicit language. The microphone control inserts the transcript into the question box for review.
- Setup: use **Pull model** in the sidebar or run `ollama pull qwen3.5:4b`. For speech recognition, build TinyASR with `cargo rustc --release --features c-api --crate-type cdylib`, place the required language packs and `silero_vad.onnx.gz` from `TelegramMessenger/TinyASR` in `data/tinyasr/models/`, and configure `TINYASR_LIBRARY` and `TINYASR_MODEL_DIR`. Full instructions are in `frontend-v2/README.md`; tests are in `tests/test_ollama_and_asr.py`.

## Future Backlog

These features are outside the current implementation:

- Read-aloud text-to-speech.
- Study tools: summaries, quizzes, flashcards, and glossaries.
- Additional Indic languages.
- Heritage manuscript mode.
