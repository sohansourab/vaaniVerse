# VāṇiVerse

A local-first reading room for asking questions about PDFs in **Telugu**, **Tenglish** (Telugu typed in English letters, such as *"aathma ante emiti"*), and **English**. VāṇiVerse extracts text from digital and scanned documents, retrieves relevant passages, and answers with citations to the original pages.

**VāṇiVerse v2**, on the `v2` branch, is a React interface with a FastAPI backend. It uses local BGE-M3 embeddings, FAISS and BM25 retrieval, and [Ollama](https://ollama.com) for answer generation. The existing [Hugging Face Spaces demo](https://sohansourab-vaaniverse.hf.space) runs the earlier Gradio interface.

## Features

- **Document workspaces:** organize PDFs into persistent workspaces and choose which documents to search.
- **OCR and review:** extract Unicode text, fall back to OCR for scanned pages and legacy fonts, and correct extracted text to re-index a page.
- **Bilingual hybrid retrieval:** expand questions between Telugu and English, handle Tenglish, and combine BGE-M3 dense search with BM25 keyword search.
- **Interactive citations:** open the cited PDF page and see the supporting passage highlighted.
- **Local model management:** check Ollama's status, select an installed model, or download a model from the sidebar.
- **Offline voice input:** optionally dictate Telugu or English questions with [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), then review the transcript before sending.
- **Optional cloud fallback:** provide your own Groq key for a request. V2 neither stores nor logs that key.

## Quickstart

Requires Python 3.12+, Node.js 20.19+ or 22.12+, and Ollama. The initial download of models and dependencies needs an internet connection.

### Windows (PowerShell)

```powershell
git clone --branch v2 https://github.com/sohansourab/vaaniVerse.git
Set-Location vaaniVerse
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux and macOS (Bash)

```bash
git clone --branch v2 https://github.com/sohansourab/vaaniVerse.git
cd vaaniVerse
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Download models and start

In `.env`, set `OLLAMA_MODEL=qwen3.5:4b`. Then download the language and embedding models and build the interface:

```bash
ollama pull qwen3.5:4b
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
npm --prefix frontend-v2 ci
npm --prefix frontend-v2 run build
```

Start Ollama if it is not already running:

```bash
ollama serve
```

In a terminal with the virtual environment activated, start VāṇiVerse offline.

PowerShell:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Bash:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), create a workspace, and upload your PDFs. For frontend development, run `npm --prefix frontend-v2 run dev` alongside the backend and open [http://127.0.0.1:5173](http://127.0.0.1:5173).

### Optional OCR and speech recognition

- **OCR:** install Tesseract with Telugu and English language data, then run `pip install -r requirements-ocr.txt` and `python -m scripts.fetch_ocr_tessdata`. See [docs/OCR.md](docs/OCR.md).
- **Speech recognition:** follow the [TinyASR setup instructions](frontend-v2/README.md#offline-speech-recognition-with-tinyasr). The application starts normally when TinyASR is absent, and the microphone button is disabled.

## How it works

```text
PDF upload → text extraction / OCR → chunks → FAISS + BM25 indexes per workspace
Question   → bilingual query expansion → hybrid retrieval → reciprocal rank fusion
           → local Ollama answer → citation verification → answer and source pages
```

| Path | Contents |
| --- | --- |
| `backend/` | V2 FastAPI application, workspaces, Ollama downloads, and TinyASR adapter |
| `frontend-v2/` | React + Vite reading room |
| `ingestion/` | PDF parsing, OCR, normalization, and chunking |
| `retrieval/` | Embeddings, vector storage, query expansion, and hybrid search |
| `reasoning/` | Prompting, answer generation, and citation verification |
| `eval/` | Retrieval and answer evaluation scripts |
| `tests/` | Automated tests |

## Configuration

Copy `.env.example` to `.env` and adjust values as needed. `.env` is gitignored; never commit secrets.

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Preferred local language model; `.env.example` sets `qwen2.5:3b` |
| `EMBEDDING_DEVICE` | `cpu` | Device for BGE-M3 embeddings; use `cuda` for a supported GPU |
| `VAANIVERSE_WORKSPACES_DIR` | `workspaces/` | Persistent storage for v2 PDFs and indexes |
| `VANIVERSE_API_KEY` | empty | When set, requires this key in the `X-API-Key` header for v2 API requests |
| `VAANIVERSE_V2_ALLOWED_HOSTS` | empty | Additional comma-separated hostnames allowed to call the v2 API |
| `VAANIVERSE_V2_CORS_ORIGINS` | local development origins | Comma-separated replacement list of allowed browser origins |
| `V2_QUERY_EXPANSION` | `llm` | `llm`, `fallback` (deterministic only), or `off` |
| `V2_HYBRID_ALPHA` | `0.8` | V2 dense retrieval weight; the remainder goes to BM25 |
| `OCR_DPI` | `200` | Resolution for OCR rendering |
| `SCORE_THRESHOLD_TELUGU` | `0.41` | Minimum similarity for Telugu queries |
| `SCORE_THRESHOLD_ROMAN` | `0.46` | Minimum similarity for Romanized Telugu and English queries |
| `TINYASR_LIBRARY` | auto-detected | Path to the optional TinyASR shared library |
| `TINYASR_MODEL_DIR` | `data/tinyasr` | Directory containing TinyASR language packs and Silero VAD |

See the [v2 guide](frontend-v2/README.md) for more settings and API details.

## Deployment

V2 currently runs as a single-user local application. The options below are possible deployment approaches; the existing `Dockerfile` builds and starts the legacy API in `api/main.py`.

| Approach | Best for | Considerations |
| --- | --- | --- |
| Local production build | Personal use on one computer | Works today with the quickstart above |
| Home server with Tailscale | Private access from your other devices | Keeps documents and models on your hardware; requires HTTPS access for microphone use on remote origins |
| Docker Compose with Ollama | Self-hosting on a VPS, GPU server, or NAS | Needs a new v2 container image and persistent volumes |
| CPU container with Groq | Lower-cost online demo | Needs user accounts or another access-control layer; questions and retrieved passages are sent to Groq |
| Separate Hugging Face Docker Space | Public demonstration | Needs persistent storage and a plan for Ollama or Groq |
| Desktop app with Tauri or Electron | Offline installation by nontechnical users | Needs packaging for Python, the frontend, and model downloads |

Any remote deployment should account for these requirements:

- Run **one backend worker and one instance**, because workspace locks and indexing jobs are process-local.
- Persist `VAANIVERSE_WORKSPACES_DIR`, the Hugging Face model cache, and Ollama models. Back up workspaces regularly.
- Serve over HTTPS and configure `VAANIVERSE_V2_ALLOWED_HOSTS`. Browser microphone access requires HTTPS or localhost.
- Set `VANIVERSE_API_KEY` and place the app behind an authenticated reverse proxy. This is a shared key; workspaces separate collections and do not provide per-user accounts.
- Keep Ollama on a private network. BGE-M3 is about 2.2 GB on disk, and the language model needs additional memory.
- Disable proxy buffering and allow long timeouts for streamed model downloads.

## Evaluation & Testing

PowerShell:

```powershell
pip install -r requirements-dev.txt
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HYBRID_ENABLED = "false"
$env:OLLAMA_MODEL = "qwen3.5:4b"
python -m pytest -q
npm --prefix frontend-v2 run build
```

Bash:

```bash
pip install -r requirements-dev.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYBRID_ENABLED=false OLLAMA_MODEL=qwen3.5:4b python -m pytest -q
npm --prefix frontend-v2 run build
```

Run the v2 retrieval benchmark against a local index with:

```bash
python eval/run_v2_eval.py --mode llm --out eval/v2_llm.json
```

On a 53-query benchmark, bilingual query expansion improved recall@5 from **0.4324 to 0.5405** and MRR from **0.3149 to 0.3649**, with higher latency. See [docs/EVALUATION.md](docs/EVALUATION.md) for the methodology and other results.

## Earlier versions

The repository retains the earlier interfaces, which share the ingestion, retrieval, and reasoning modules:

- **Gradio:** `app.py` is the entry point for Hugging Face Spaces.
- **Legacy API and Streamlit:** ingest documents with `python -m scripts.ingest_documents --input data/documents/<file>.pdf`, then run `uvicorn api.main:app --reload` and `streamlit run frontend/app.py` in separate terminals. The legacy API supports FAISS or Qdrant and can use a server-configured Groq key through `LLM_PROVIDER=groq`.
- **Legacy deployment:** see [docs/DEPLOY.md](docs/DEPLOY.md).

## Documentation

- [V2 setup and usage](frontend-v2/README.md)
- [V2 roadmap](V2_ROADMAP.md)
- [Architecture](docs/ARCHITECTURE.md)
- [OCR](docs/OCR.md)
- [Evaluation](docs/EVALUATION.md)

## License

VāṇiVerse is released under the [MIT License](LICENSE). Optional TinyASR and its models are installed separately and use GPL-3.0-or-later.
