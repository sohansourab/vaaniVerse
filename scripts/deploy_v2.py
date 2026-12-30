"""Deploy VāṇiVerse v2 with Docker Compose or as a native local server."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".env.deploy"
BGE_FILES = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "colbert_linear.pt",
    "sparse_linear.pt",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "1_Pooling/*",
]


def log(message: str) -> None:
    print(f"[vaaniverse] {message}", flush=True)


def read_config(path: Path = CONFIG) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key.strip()] = value
    return values


def write_config(values: dict[str, str], path: Path = CONFIG) -> None:
    content = "# VāṇiVerse v2 deployment settings. Keep this file private.\n"
    content += "".join(f"{key}={value}\n" for key, value in values.items())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def init_config() -> dict[str, str]:
    values = read_config()
    if not CONFIG.exists():
        values = {
            "VAANIVERSE_PORT": "8080",
            "VANIVERSE_API_KEY": secrets.token_urlsafe(32),
            "OLLAMA_MODEL": "qwen3.5:4b",
            "VAANIVERSE_PUBLIC_HOST": "",
        }
        write_config(values)
        log(f"Created {CONFIG.name} with a generated server API key.")
    elif not values.get("VANIVERSE_API_KEY"):
        values["VANIVERSE_API_KEY"] = secrets.token_urlsafe(32)
        write_config(values)
        log(f"Generated a server API key in {CONFIG.name}.")
    return values


def request_json(url: str, payload: dict | None = None, timeout: float = 5):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ollama_models(base: str) -> list[str]:
    data = request_json(f"{base.rstrip('/')}/api/tags", timeout=3)
    return [m.get("name") or m.get("model") or "" for m in data.get("models", [])]


def has_model(models: list[str], model: str) -> bool:
    if model in models:
        return True
    return ":" not in model.rsplit("/", 1)[-1] and f"{model}:latest" in models


def pull_ollama(base: str, model: str) -> None:
    log(f"Downloading Ollama model {model}. The first download can take several minutes.")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/api/pull",
        data=json.dumps({"model": model, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    last_status = None
    last_percent = -10
    with urllib.request.urlopen(request, timeout=300) as response:
        for raw in response:
            if not raw.strip():
                continue
            event = json.loads(raw)
            if event.get("error"):
                raise RuntimeError(f"Ollama download failed: {event['error']}")
            status = event.get("status", "")
            total = event.get("total") or 0
            percent = int(100 * (event.get("completed") or 0) / total) if total else 0
            if status != last_status or (total and percent >= last_percent + 10):
                log(f"{status} {percent}%" if total else status)
                last_status = status
                last_percent = percent
            if status == "success":
                return
    raise RuntimeError("Ollama download ended before completion.")


def embedding_command(download: bool) -> list[str]:
    code = (
        "import json, os, sys\n"
        "from huggingface_hub import snapshot_download\n"
        "model = os.getenv('EMBEDDING_MODEL_NAME', 'BAAI/bge-m3')\n"
        "kwargs = {'allow_patterns': json.loads(sys.argv[2])} if model == 'BAAI/bge-m3' else {}\n"
        "snapshot_download(model, local_files_only=sys.argv[1] == 'check', **kwargs)\n"
    )
    return [sys.executable, "-c", code, "download" if download else "check", json.dumps(BGE_FILES)]


def ensure_embeddings(env: dict[str, str]) -> None:
    model = env.get("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    if Path(model).is_dir():
        return
    offline = dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run(embedding_command(False), env=offline, cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode == 0:
        log(f"Embedding model {model} is available locally.")
        return
    if env.get("VAANIVERSE_DOWNLOAD_MODELS", "true").lower() in {"0", "false", "no"}:
        raise RuntimeError(f"Embedding model {model} is missing and model downloads are disabled.")
    log(f"Downloading embedding model {model} for the first time.")
    online = dict(env, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    subprocess.run(embedding_command(True), env=online, cwd=ROOT, check=True)


def ensure_ollama(env: dict[str, str], wait_seconds: int = 60) -> None:
    base = env.get("OLLAMA_BASE_URL", "http://localhost:11434")
    model = env.get("OLLAMA_MODEL", "qwen3.5:4b")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            models = ollama_models(base)
            break
        except (OSError, ValueError):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Ollama is not reachable at {base}.") from None
            time.sleep(1)
    if has_model(models, model):
        log(f"Ollama model {model} is available locally.")
        return
    if env.get("VAANIVERSE_DOWNLOAD_MODELS", "true").lower() in {"0", "false", "no"}:
        raise RuntimeError(f"Ollama model {model} is missing and model downloads are disabled.")
    pull_ollama(base, model)


def configure_access(env: dict[str, str], require_key: bool = False) -> None:
    host = env.get("VAANIVERSE_PUBLIC_HOST", "").strip().lower()
    if host:
        import re
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::[0-9]{1,5})?", host):
            raise RuntimeError("VAANIVERSE_PUBLIC_HOST must be a hostname, optionally followed by a port.")
        hostname = host.split(":")[0]
        existing = [h.strip() for h in env.get("VAANIVERSE_V2_ALLOWED_HOSTS", "").split(",") if h.strip()]
        env["VAANIVERSE_V2_ALLOWED_HOSTS"] = ",".join(dict.fromkeys(existing + [hostname]))
        origins = [o.strip() for o in env.get("VAANIVERSE_V2_CORS_ORIGINS", "").split(",") if o.strip()]
        if not origins:
            origins = [
                "http://localhost:5173", "http://127.0.0.1:5173",
                "http://localhost:4173", "http://127.0.0.1:4173",
                "http://localhost:8000", "http://127.0.0.1:8000",
            ]
        env["VAANIVERSE_V2_CORS_ORIGINS"] = ",".join(dict.fromkeys(origins + [f"https://{host}"]))
    if (require_key or host or env.get("VAANIVERSE_V2_ALLOWED_HOSTS", "").strip()) and not env.get("VANIVERSE_API_KEY", "").strip():
        raise RuntimeError("Set VANIVERSE_API_KEY before starting a shared deployment.")


def offline_env(env: dict[str, str]) -> dict[str, str]:
    return dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")


def serve(env: dict[str, str], host: str, port: int) -> int:
    env = offline_env(env)
    command = [
        sys.executable, "-m", "uvicorn", "backend.main:app",
        "--host", host, "--port", str(port), "--workers", "1", "--no-access-log",
    ]
    log(f"Starting VāṇiVerse on http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}")
    if os.name != "nt":
        os.chdir(ROOT)
        os.execve(sys.executable, command, env)
    try:
        return subprocess.call(command, cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 0


def tailscale_executable() -> str:
    found = shutil.which("tailscale")
    if found:
        return found
    if os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Tailscale is not installed. Install it from https://tailscale.com/download and sign in.")


def tailscale_host() -> str:
    executable = tailscale_executable()
    result = subprocess.run([executable, "status", "--json"], capture_output=True, text=True, check=True)
    status = json.loads(result.stdout)
    if status.get("BackendState") != "Running":
        raise RuntimeError("Tailscale is not connected. Sign in to Tailscale and try again.")
    host = (status.get("Self") or {}).get("DNSName", "").rstrip(".").lower()
    if not host:
        raise RuntimeError("Tailscale did not return a DNS name. Enable MagicDNS and HTTPS in Tailscale.")
    return host


def compose_command(gpu: bool = False) -> list[str]:
    command = ["docker", "compose", "--env-file", str(CONFIG), "-f", str(ROOT / "compose.yaml")]
    if gpu:
        command += ["-f", str(ROOT / "compose.gpu.yaml")]
    return command


def run(command: list[str], **kwargs) -> None:
    subprocess.run(command, cwd=ROOT, check=True, **kwargs)


def local_python() -> str:
    candidate = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(candidate) if candidate.is_file() else sys.executable


def port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def native(args, config: dict[str, str]) -> int:
    python = local_python()
    if (ROOT / ".venv").is_dir() and Path(python) != Path(sys.executable) and os.path.normcase(os.path.abspath(python)) != os.path.normcase(os.path.abspath(sys.executable)):
        return subprocess.call([python, str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT)

    from dotenv import dotenv_values

    env = dict(os.environ)
    for key, value in dotenv_values(ROOT / ".env").items():
        if value is not None:
            env.setdefault(key, value)
    env.update(config)
    if args.port:
        env["VAANIVERSE_PORT"] = str(args.port)
    port = int(env.get("VAANIVERSE_PORT", "8080"))
    if port_in_use(port):
        raise RuntimeError(f"Port {port} is already in use. Stop that server or choose another port with --port.")

    configure_access(env)
    dist = ROOT / "frontend-v2" / "dist" / "index.html"
    if args.build or not dist.is_file():
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("Node.js and npm are required to build the frontend.")
        if not (ROOT / "frontend-v2" / "node_modules").is_dir():
            run([npm, "--prefix", "frontend-v2", "ci"])
        run([npm, "--prefix", "frontend-v2", "run", "build"])

    owned_ollama = None
    try:
        base = env.get("OLLAMA_BASE_URL", "http://localhost:11434")
        try:
            ollama_models(base)
        except (OSError, ValueError):
            executable = shutil.which("ollama")
            if not executable and os.name == "nt":
                candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
                if candidate.is_file():
                    executable = str(candidate)
            if not executable:
                raise RuntimeError("Ollama is not installed or is not reachable.") from None
            from urllib.parse import urlparse
            parsed = urlparse(base)
            if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise RuntimeError(f"Ollama is not reachable at {base}.") from None
            log("Starting Ollama.")
            ollama_env = dict(env, OLLAMA_HOST=parsed.netloc)
            owned_ollama = subprocess.Popen([executable, "serve"], env=ollama_env)
        ensure_embeddings(env)
        ensure_ollama(env)
        if args.tailscale:
            run([tailscale_executable(), "serve", "--bg", "--https=443", f"http://127.0.0.1:{port}"])
            log(f"Private HTTPS address: https://{env['VAANIVERSE_PUBLIC_HOST']}")
        log(f"Enter the VANIVERSE_API_KEY value from {CONFIG.name} when the app asks for a server API key.")
        return serve(env, "127.0.0.1", port)
    finally:
        if owned_ollama is not None and owned_ollama.poll() is None:
            owned_ollama.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "docker", "native", "stop", "status", "container"])
    parser.add_argument("--tailscale", action="store_true", help="Enable private HTTPS access through Tailscale Serve.")
    parser.add_argument("--gpu", action="store_true", help="Use an NVIDIA GPU for the Docker Ollama service.")
    parser.add_argument("--build", action="store_true", help="Rebuild the frontend for a native deployment.")
    parser.add_argument("--port", type=int, help="Override the local port.")
    args = parser.parse_args()

    try:
        if args.action == "container":
            env = dict(os.environ)
            configure_access(env, require_key=True)
            ensure_embeddings(env)
            ensure_ollama(env)
            return serve(env, "0.0.0.0", 8000)

        config = init_config()
        if args.port:
            config["VAANIVERSE_PORT"] = str(args.port)
        if args.tailscale:
            config["VAANIVERSE_PUBLIC_HOST"] = tailscale_host()
        if args.tailscale or (args.port and args.action == "docker"):
            write_config(config)

        if args.action == "init":
            log(f"Deployment settings are in {CONFIG}.")
            return 0

        port = int(config.get("VAANIVERSE_PORT", "8080"))
        if args.action == "native":
            return native(args, config)

        if not shutil.which("docker"):
            raise RuntimeError("Docker is not installed. Install Docker, or run: python scripts/deploy_v2.py native")
        command = compose_command(args.gpu)
        if args.action == "docker":
            configure_access(dict(config), require_key=True)
            run(command + ["up", "-d", "--build"])
            if args.tailscale:
                run([tailscale_executable(), "serve", "--bg", "--https=443", f"http://127.0.0.1:{port}"])
            log(f"VāṇiVerse: http://127.0.0.1:{port}")
            if config.get("VAANIVERSE_PUBLIC_HOST"):
                log(f"HTTPS address: https://{config['VAANIVERSE_PUBLIC_HOST']}")
            log("The first start downloads the models. Check progress with: python scripts/deploy_v2.py status")
            log(f"Use the VANIVERSE_API_KEY value from {CONFIG.name} to sign in.")
        elif args.action == "stop":
            run(command + ["stop"])
        elif args.action == "status":
            run(command + ["ps"])
            run(command + ["logs", "--tail", "40", "app"])
        return 0
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        log(f"Error: {exc}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
