---
title: VāṇiVerse
emoji: 🛕
colorFrom: yellow
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
short_description: Multilingual RAG Q&A for Telugu, Tenglish & English PDFs
---

# VāṇiVerse

Multilingual (Telugu, Romanized Telugu/Tenglish, English) RAG pipeline with hybrid retrieval, OCR fallback for legacy-font PDFs, and inline source citations.

* **Reads messy PDFs cleanly:** Even if a book is scanned or uses old fonts that turn into gibberish, it converts the pages into clean, readable text automatically.
* **Ask in your own style:** You can ask questions in **Telugu**, **English**, or **Tenglish** (Telugu typed in English letters like *"aathma ante emiti"*), and it finds the right answers inside the book.
* **Doesn't make things up:** It only answers using what is actually written in your PDF, shows you the exact page it used, and says "not found" if the question isn't in the book.
* **Fast & flexible:** It gives answers in just a few seconds using fast cloud AI (Groq), or you can run it completely privately on your own computer.

Think of it like having a friend who has read the entire Telugu book, understands your English or Tenglish questions, and points to the exact page for every answer.

## Features

- Clean Unicode extraction and automatic Tesseract OCR fallback (`300 DPI`, `tel`+`eng`) for scanned and legacy-font PDFs
- Hybrid retrieval (`BAAI/bge-m3` dense + `BM25` with RRF) over FAISS (default) or Qdrant
- Script-aware normalization (`telugu` / `roman` / `english`) and configurable similarity cutoffs
- Provider-agnostic LLM layer: Groq cloud inference with reasoning-tag stripping, plus local Ollama support with `keep_alive` / `num_ctx`
- FastAPI backend, Streamlit reading-room UI, and `PIPELINE_VERSION` guards against stale indexes

## Quickstart

Requires Python 3.12+. For OCR fallback, install the optional OCR dependencies and Tesseract language data (`pip install -r requirements-ocr.txt` and `python -m scripts.fetch_ocr_tessdata`).

### PowerShell

```powershell
git clone https://github.com/sohansourab/vaaniVerse.git
Set-Location vaaniVerse
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m scripts.ingest_documents --input data/documents/<file>.pdf
# Run the API and UI in separate terminals
uvicorn api.main:app --reload
streamlit run frontend/app.py
```

### Bash

```bash
git clone https://github.com/sohansourab/vaaniVerse.git
cd vaaniVerse
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m scripts.ingest_documents --input data/documents/<file>.pdf
# Run the API and UI in separate terminals
uvicorn api.main:app --reload
streamlit run frontend/app.py
```

## Configuration

Copy `.env.example` to `.env` and adjust values as needed. `.env` is gitignored; never commit secrets.

| Variable | Purpose | Example |
| --- | --- | --- |
| `LLM_PROVIDER` | LLM backend: `ollama` or `groq` | `ollama` |
| `GROQ_MODEL` | Groq model ID | `qwen/qwen3.8-27b` |
| `GROQ_API_KEY` | Groq API key; leave empty unless using Groq | empty |
| `OLLAMA_MODEL` | Local Ollama model | `qwen2.5:3b-instruct` |
| `VECTOR_BACKEND` | Vector store backend: `faiss` or `qdrant` | `faiss` |
| `HYBRID_ENABLED` | Enable BM25 + dense RRF fusion | `true` |
| `OCR_DPI` | Rasterization DPI for OCR fallback | `300` |
| `SCORE_THRESHOLD_TELUGU` | Minimum similarity for Telugu queries | `0.41` |
| `SCORE_THRESHOLD_ROMAN` | Minimum similarity for Roman/English queries | `0.40` |

## Evaluation & Testing

```bash
python eval/run_eval.py --offline
python -m scripts.calibrate_threshold
pytest
```

`calibrate_threshold` queries the running API at `http://127.0.0.1:8000`.

On the current 28-page `Who_Am_I_Telugu.pdf` corpus, the offline eval runs 53 queries at `top-k=5` and reports `~415 ms` p50 retrieval latency and `0.4324` overall recall@5 (English `0.5714`, Roman `0.4286`, Telugu `0.3913`).
