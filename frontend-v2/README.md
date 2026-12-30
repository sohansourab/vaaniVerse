# VāṇiVerse v2

Run these commands in PowerShell from the repository root.

## Initial setup

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm --prefix frontend-v2 ci
ollama pull qwen3.5:4b
```

The BAAI/bge-m3 embedding model must also be present in the local Hugging Face cache before running offline.

## Start locally

```powershell
ollama serve
```

In a second terminal:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In a third terminal:

```powershell
npm --prefix frontend-v2 run dev
```

Open http://127.0.0.1:5173.

To serve the production build directly from FastAPI, run `npm --prefix frontend-v2 run build` and restart the backend, then open http://127.0.0.1:8000.

Workspace data is stored in `workspaces/`. Set `VAANIVERSE_WORKSPACES_DIR` to use another directory. Run a single backend worker because workspace locks and indexing jobs are process-local.

## Query expansion

V2 translates each question between Telugu and English with local Ollama and adds deterministic Tenglish and keyword variants. The original and expanded results are fused with reciprocal rank fusion within the selected workspace documents.

| Setting | Default | Meaning |
| --- | --- | --- |
| `V2_QUERY_EXPANSION` | `llm` | `llm`: Ollama plus deterministic expansion; `fallback`: deterministic only; `off`: original query only |
| `V2_QUERY_EXPANSION_TIMEOUT` | `8` | Seconds before switching to deterministic expansion |
| `V2_QUERY_EXPANSION_MODEL` | request model or `OLLAMA_MODEL` | Override the local Ollama model used for expansion |
| `V2_QUERY_EXPANSION_WEIGHT` | `1.0` | Fusion weight of each expanded query relative to the original |
| `V2_HYBRID_ALPHA` | `0.8` | Dense retrieval weight; the remainder goes to BM25 |

An individual ask request can set `"expand_query": false`. See `docs/EVALUATION.md` for benchmark results.

## Source viewer and OCR review

Click a citation to open the original PDF page in the right drawer. The document's review button in the sidebar opens **OCR Review** directly.

- `GET /api/workspaces/{wid}/documents/{doc_id}/pages` lists pages and OCR quality indicators.
- `GET /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` returns a 1-indexed page as a base64 PNG with its text and quality indicators. Use `?format=meta` for the same JSON without the embedded image, `?format=png` for raw PNG bytes, or `?format=text` for text and metadata only. Pass `?chunk_id=...` to locate a cited passage. The source viewer requests `format=meta` and fetches the PNG separately with `X-API-Key`.
- `PATCH /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` accepts `{ "text": "..." }` and re-indexes only that page.

## Local Ollama models

Start Ollama with `ollama serve`. V2 connects to `http://localhost:11434` by default; set `OLLAMA_BASE_URL` to use another server. `GET /api/ollama/status` reports availability, installed models, and the active model.

In the left sidebar, enter a model such as `qwen3.5:4b` or `qwen2.5:7b` and select **Pull model**. `POST /api/ollama/pull` accepts `{ "model": "qwen3.5:4b" }` and streams newline-delimited JSON progress. You can also run `ollama pull qwen3.5:4b` in a terminal. Downloading requires internet access; installed models run locally afterward.

## Offline speech recognition with TinyASR

Speech recognition is optional. If TinyASR is missing, the backend still starts, `GET /api/asr/status` reports why it is unavailable, and the microphone button is disabled.

1. Install a current Rust toolchain and build TinyASR as a shared library:

   ```powershell
   git clone https://github.com/dkaraush/tinyasr.git
   cd tinyasr
   cargo rustc --release --features c-api --crate-type cdylib
   ```

   The output is `target/release/tinyasr.dll` on Windows, `libtinyasr.so` on Linux, or `libtinyasr.dylib` on macOS.

2. From the VāṇiVerse repository root, download only the required packs. Run this initial download in a terminal where `HF_HUB_OFFLINE` is unset:

   ```powershell
   hf download TelegramMessenger/TinyASR models/ta-te-kn-ml.tzf.gz models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz --local-dir data/tinyasr
   ```

   `ta-te-kn-ml` covers Tamil, Telugu, Kannada, and Malayalam. For Hindi, also download `models/hi-mr-ur.tzf.gz`. The adapter reads both gzip-compressed and uncompressed files.

3. Copy the built library into `data/tinyasr/`, or configure its location in `.env`:

   ```dotenv
   TINYASR_LIBRARY=C:/path/to/tinyasr/target/release/tinyasr.dll
   TINYASR_MODEL_DIR=data/tinyasr/models
   ```

4. Restart the backend with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Choose `te` or `en` beside the question box, record, and stop to insert the transcript for review.

`POST /api/transcribe` accepts multipart fields `file` and `language` (default `te`) and returns `{ "text": "...", "language": "te", "duration_ms": 1000 }`. Audio can be up to 20 MB and 120 seconds. PCM WAV works without additional dependencies, and the browser converts microphone recordings to WAV. To upload WebM or MP3 directly to the API, install FFmpeg on `PATH` or install the optional `av` Python package.

TinyASR and its models use GPL-3.0-or-later. They are installed separately and are not bundled with VāṇiVerse.

## Tests

```powershell
python -m pytest -q tests/test_workspaces.py tests/test_query_expansion.py
npm --prefix frontend-v2 run build
```
