# Deploy VāṇiVerse v2

Run VāṇiVerse v2 privately on your own computer or a home server. Docker Compose runs the React interface and FastAPI backend in one container, with Ollama in a separate private container. A native launcher is also available for computers without Docker.

The first start downloads BGE-M3 and `qwen3.5:4b`. Subsequent starts use the saved models, and the application runs with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Allow at least 10 GB of free disk space for models and the application, plus space for your documents.

Run all commands from the repository root.

## Docker Compose

Install Docker with Docker Compose v2 and Python 3.12+ for the launcher.

```bash
python scripts/deploy_v2.py init
python scripts/deploy_v2.py docker
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). When prompted, enter the `VANIVERSE_API_KEY` value from `.env.deploy`. The launcher generates this key and stores deployment settings in that gitignored file.

For an NVIDIA GPU, install the NVIDIA Container Toolkit on the host and run:

```bash
python scripts/deploy_v2.py docker --gpu
```

This enables the GPU for Ollama. Embeddings continue to run on the CPU.

Manage the deployment:

```bash
python scripts/deploy_v2.py status
python scripts/deploy_v2.py stop
```

You can also use Docker Compose directly:

```bash
docker compose --env-file .env.deploy up -d --build
docker compose --env-file .env.deploy ps
```

The image includes Tesseract with Telugu and English data and FFmpeg for audio decoding. To add optional TinyASR speech recognition, build the Linux shared library as described in the [v2 guide](../frontend-v2/README.md#offline-speech-recognition-with-tinyasr), then copy the library and model files into the container:

```bash
docker compose --env-file .env.deploy cp libtinyasr.so app:/app/data/tinyasr/libtinyasr.so
docker compose --env-file .env.deploy cp models app:/app/data/tinyasr/
```

## Native deployment without Docker

Complete the Python and Node.js installation from the [main README](../README.md), and install Ollama. Then run:

```bash
python scripts/deploy_v2.py native --build
```

The launcher builds the frontend, starts Ollama if needed, checks the models, and serves the production app on port 8080. Later starts can omit `--build` unless the frontend has changed. Press Ctrl+C to stop it. Native deployment uses the existing `workspaces/` directory.

Run only one server against a given workspace directory, because indexing locks are local to each process.

## Private access from other devices

Install [Tailscale](https://tailscale.com/download) on the server and on the devices you want to use, sign in to the same tailnet, and enable MagicDNS and HTTPS certificates in the Tailscale admin console.

```bash
python scripts/deploy_v2.py docker --tailscale
```

Or, for a native deployment:

```bash
python scripts/deploy_v2.py native --tailscale
```

The launcher detects your `*.ts.net` hostname, allows that host and its HTTPS origin, and configures Tailscale Serve. Open the HTTPS address it prints on your other devices. HTTPS also enables microphone recording.

To stop sharing:

```bash
tailscale serve --https=443 off
```

Then clear `VAANIVERSE_PUBLIC_HOST` in `.env.deploy` and restart the deployment.

For a VPS, put an HTTPS reverse proxy such as Caddy in front of `127.0.0.1:8080`, set `VAANIVERSE_PUBLIC_HOST` to your domain, and restrict access further with the proxy. With the default settings, V2 is a single-user app: everyone who can open it shares the same workspaces.

To share one link without exposing your own PDFs, turn on browser session isolation before starting the launcher:

```bash
V2_SESSION_ISOLATION=on python scripts/deploy_v2.py native --tailscale
```

On PowerShell:

```powershell
$env:V2_SESSION_ISOLATION="on"; python scripts/deploy_v2.py native --tailscale
```

Each browser then receives an HttpOnly `vv_session` cookie and sees only the workspaces created in `workspaces/sessions/<session>/`. Your existing `workspaces/` libraries stay hidden. The launcher still configures Tailscale Serve. If you publish that address with Tailscale Funnel, leave isolation on.

`VANIVERSE_API_KEY` stays required. Set `V2_PUBLIC_DEMO=on` only when Funnel visitors should use the app without that key.

## Settings

| Variable in `.env.deploy` | Default | Purpose |
| --- | --- | --- |
| `VAANIVERSE_PORT` | `8080` | Port published on the host's loopback address |
| `VANIVERSE_API_KEY` | generated | Required API key for the deployment |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Default Ollama model |
| `VAANIVERSE_PUBLIC_HOST` | empty | HTTPS hostname used to reach the app remotely |
| `VAANIVERSE_DOWNLOAD_MODELS` | `true` | Download missing models at startup; set to `false` to require all models to exist |
| `V2_QUERY_EXPANSION` | `llm` | Query expansion mode |
| `V2_SESSION_ISOLATION` | `off` | Set to `on` to give each browser its own workspaces |
| `V2_PUBLIC_DEMO` | `off` | Set to `on` to allow visitors without `VANIVERSE_API_KEY` |

## Backups and migration

Docker stores workspaces, embedding models, speech models, and Ollama models in named volumes. Stopping the deployment preserves these volumes. `docker compose --env-file .env.deploy down -v` deletes them.

To back up Docker workspaces, stop the app and copy its workspace directory:

```bash
docker compose --env-file .env.deploy stop app
docker compose --env-file .env.deploy cp app:/app/workspaces ./workspaces-backup
docker compose --env-file .env.deploy start app
```

To move existing local workspaces into a new Docker deployment, stop the local server, start Docker once so the containers exist, and then run:

```bash
docker compose --env-file .env.deploy stop app
docker compose --env-file .env.deploy cp workspaces/. app:/app/workspaces
```

After copying, fix ownership before starting the app:

```bash
docker compose --env-file .env.deploy run --rm --no-deps --user root --entrypoint chown app -R appuser:appuser /app/workspaces
docker compose --env-file .env.deploy start app
```

Keep backups private because they contain your documents.
