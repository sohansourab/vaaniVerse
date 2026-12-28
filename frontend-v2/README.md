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
- `GET /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` returns a 1-indexed page as a base64 PNG with its text and quality indicators. Use `?format=png` for raw PNG bytes or `?format=text` for text and metadata only. Pass `?chunk_id=...` to locate a cited passage.
- `PATCH /api/workspaces/{wid}/documents/{doc_id}/pages/{page_num}` accepts `{ "text": "..." }` and re-indexes only that page.

## Tests

```powershell
python -m pytest -q tests/test_workspaces.py tests/test_query_expansion.py
npm --prefix frontend-v2 run build
```
