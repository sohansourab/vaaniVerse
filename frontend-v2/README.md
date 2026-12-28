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

## Tests

```powershell
python -m pytest -q tests/test_workspaces.py
npm --prefix frontend-v2 run build
```
