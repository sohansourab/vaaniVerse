# VāṇiVerse [vaaniverse](https://vaaniverse.tech)

VāṇiVerse is an offline-first conversational RAG tool for **Telugu, Tenglish, and English** PDFs. It extracts text from digital and scanned documents and answers questions with citations to the original pages. Documents, search indexes, and language models run locally by default.

The current application lives on the **`main`** branch. It is a private FastAPI and React/Vite app with separate document workspaces, hybrid search, source viewing, OCR review, local Ollama models, and on-device speech recognition.

## Features

- **Private workspaces:** Each workspace stores its own FAISS and BM25 indexes and document manifests under `workspaces/`.
- **Multilingual hybrid search:** Combines `BAAI/bge-m3` embeddings and BM25 with local bilingual query expansion. On the cleaned [evaluation set](docs/EVALUATION.md) of 37 in-corpus questions, measured on the 28-page `Who_Am_I_Telugu.pdf`, recall@5 is **94.59%**.
- **Interactive source viewer and OCR review:** View original PDF pages with highlighted citations, filter pages that need review, and edit and re-index individual pages.
- **Local LLM management:** Check Ollama's status, switch between installed models, and download models such as `qwen3.5:4b` from the sidebar.
- **Offline voice input:** Optional on-device [`TelegramMessenger/TinyASR`](https://github.com/dkaraush/tinyasr) speech recognition for Telugu, English, Tamil, Kannada, and Malayalam, using Silero VAD. The app works normally when TinyASR is not installed.

## Tech stack

FastAPI, React + Vite, `BAAI/bge-m3`, FAISS + BM25, PyMuPDF, Ollama, `TelegramMessenger/TinyASR`.

## Quick start

Requires Python 3.12+, Node.js 20.19+ or 22.12+, and [Ollama](https://ollama.com). The first start downloads the required models.

```powershell
git clone https://github.com/sohansourab/vaaniVerse.git
Set-Location vaaniVerse
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
npm --prefix frontend-v2 ci
```

### Native launcher

```powershell
.\.venv\Scripts\python.exe scripts/deploy_v2.py native --build
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) and sign in with `VANIVERSE_API_KEY` from `.env.deploy`.

### Private phone access with Tailscale

Install Tailscale and sign in on both your computer and phone, then run:

```powershell
.\.venv\Scripts\python.exe scripts/deploy_v2.py native --tailscale
```

### Docker Compose

Use [`compose.yaml`](compose.yaml) to run the app and Ollama in containers:

```bash
python scripts/deploy_v2.py init
docker compose --env-file .env.deploy up -d --build
```

See the [deployment guide](docs/DEPLOY-V2.md) for full deployment, backup, and Tailscale instructions.

## Documentation

- [Deployment guide](docs/DEPLOY-V2.md)
- [Ollama, TinyASR, and development setup](frontend-v2/README.md)
- [OCR setup](docs/OCR.md)
- [Evaluation](docs/EVALUATION.md)
- [Roadmap](V2_ROADMAP.md)

## Privacy

`.env.deploy` and `workspaces/` are gitignored, so each new local installation starts with empty workspaces; remove personal PDFs before sharing a hosted server's access key.

## License

VāṇiVerse is released under the [MIT License](LICENSE). Optional TinyASR and its models are installed separately under GPL-3.0-or-later.
