"""Local Ollama management and optional offline speech recognition."""
from __future__ import annotations

import ctypes
import gzip
import io
import json
import wave
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as api
from backend import asr, ollama
from core import security


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setenv("TINYASR_LIBRARY", str(tmp_path / "missing-tinyasr.dll"))
    monkeypatch.setenv("TINYASR_MODEL_DIR", str(tmp_path / "models"))
    recognizer = asr.TinyASR()
    monkeypatch.setattr(asr, "recognizer", recognizer)
    with TestClient(api.create_app(tmp_path / "workspaces")) as test_client:
        yield test_client
    recognizer.close()


def wav_bytes(seconds=0.5, rate=16000, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        count = int(seconds * rate)
        samples = (np.sin(np.arange(count) * 2 * np.pi * 220 / rate) * 8000).astype("<i2")
        if channels > 1:
            samples = np.repeat(samples[:, None], channels, axis=1)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def test_ollama_status_reachable(client, monkeypatch):
    seen = []

    def get(url, **kwargs):
        seen.append(url)
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:7b"}, {"name": "qwen3.5:4b"}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(api, "OLLAMA_BASE_URL", "http://localhost:11434/")
    monkeypatch.setattr(api, "OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.setattr(api.httpx, "get", get)
    response = client.get("/api/ollama/status")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["base_url"] == "http://localhost:11434"
    assert body["models"] == ["qwen2.5:7b", "qwen3.5:4b"]
    assert body["active_model"] == "qwen3.5:4b"
    assert seen == ["http://localhost:11434/api/tags"]


def test_ollama_status_unreachable(client, monkeypatch):
    def get(url, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(api.httpx, "get", get)
    response = client.get("/api/ollama/status")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["models"] == []
    assert body["base_url"]
    assert body["active_model"] == api.OLLAMA_MODEL


def test_ollama_status_cached_within_ttl(client, monkeypatch):
    seen = []

    def get(url, **kwargs):
        seen.append(url)
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen3.5:4b"}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(api.httpx, "get", get)
    first = client.get("/api/ollama/status")
    second = client.get("/api/ollama/status")
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["models"] == ["qwen3.5:4b"]
    assert seen == [f"{api.OLLAMA_BASE_URL.rstrip('/')}/api/tags"]


def test_ollama_status_cache_clears_and_pull_invalidates(client, monkeypatch):
    seen = []
    models = [{"name": "qwen3.5:4b"}]

    def get(url, **kwargs):
        seen.append(url)
        return httpx.Response(
            200,
            json={"models": list(models)},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(api.httpx, "get", get)
    assert client.get("/api/ollama/status").json()["models"] == ["qwen3.5:4b"]
    assert client.get("/api/ollama/status").json()["models"] == ["qwen3.5:4b"]
    assert len(seen) == 1

    api.clear_ollama_status_cache()
    models.append({"name": "qwen2.5:7b"})
    assert client.get("/api/ollama/status").json()["models"] == ["qwen3.5:4b", "qwen2.5:7b"]
    assert len(seen) == 2

    def handler(request):
        events = [{"status": "pulling manifest"}, {"status": "success"}]
        return httpx.Response(200, content="".join(json.dumps(e) + "\n" for e in events))

    mock_pull(monkeypatch, handler)
    models.append({"name": "llama3:latest"})
    pull = client.post("/api/ollama/pull", json={"model": "llama3:latest"})
    assert pull.status_code == 200, pull.text
    assert client.get("/api/ollama/status").json()["models"] == [
        "qwen3.5:4b", "qwen2.5:7b", "llama3:latest",
    ]
    assert len(seen) == 3


def mock_pull(monkeypatch, handler):
    original = httpx.AsyncClient

    def factory(**kwargs):
        return original(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(
        ollama,
        "httpx",
        SimpleNamespace(
            AsyncClient=factory,
            Timeout=httpx.Timeout,
            HTTPError=httpx.HTTPError,
        ),
    )


@pytest.mark.parametrize(
    "payload",
    [{}, {"model": ""}, {"model": "   "}, {"model": 4}, {"model": None},
     {"model": "bad model"}, {"model": "a" * 201}],
)
def test_pull_validation(client, monkeypatch, payload):
    def handler(request):
        pytest.fail("Invalid requests must not contact Ollama.")

    mock_pull(monkeypatch, handler)
    assert client.post("/api/ollama/pull", json=payload).status_code == 422


def test_pull_streams_progress(client, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        events = [
            {"status": "pulling manifest"},
            {"status": "downloading", "digest": "sha256:abc", "total": 100, "completed": 40},
            {"status": "downloading", "digest": "sha256:abc", "total": 100, "completed": 100},
            {"status": "success"},
        ]
        return httpx.Response(200, content="".join(json.dumps(e) + "\n" for e in events))

    mock_pull(monkeypatch, handler)
    response = client.post("/api/ollama/pull", json={"model": "  qwen2.5:7b  "})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [e["status"] for e in events] == [
        "pulling manifest", "downloading", "downloading", "success",
    ]
    assert events[1]["completed"] == 40
    assert events[-1]["done"] is True
    assert str(requests[0].url) == f"{api.OLLAMA_BASE_URL.rstrip('/')}/api/pull"
    assert json.loads(requests[0].content) == {"model": "qwen2.5:7b", "stream": True}


@pytest.mark.parametrize(
    "content,expected",
    [
        ('{"error":"model not found"}\n', "model not found"),
        ('{"status":"pulling manifest"}\n', "before reporting success"),
    ],
)
def test_pull_reports_stream_errors(client, monkeypatch, content, expected):
    mock_pull(monkeypatch, lambda request: httpx.Response(200, content=content))
    response = client.post("/api/ollama/pull", json={"model": "unknown:latest"})
    events = [json.loads(line) for line in response.text.splitlines()]
    assert expected in events[-1]["error"]


def test_pull_when_ollama_is_offline(client, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    mock_pull(monkeypatch, handler)
    response = client.post("/api/ollama/pull", json={"model": "qwen3.5:4b"})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_asr_unavailable_does_not_prevent_startup(client):
    assert client.get("/api/health").status_code == 200
    status = client.get("/api/asr/status")
    assert status.status_code == 200
    assert status.json()["available"] is False
    assert "TinyASR" in status.json()["reason"]

    response = client.post(
        "/api/transcribe",
        files={"file": ("question.wav", wav_bytes(), "audio/wav")},
        data={"language": "te"},
    )
    assert response.status_code == 503
    assert "TINYASR_LIBRARY" in response.json()["detail"]


@pytest.fixture
def native(monkeypatch, tmp_path, client):
    library = tmp_path / "tinyasr.dll"
    library.write_bytes(b"mock")
    models = tmp_path / "models"
    models.mkdir()
    for name in ("ta-te-kn-ml.tzf", "en-ru-uk.tzf", "silero_vad.onnx"):
        (models / f"{name}.gz").write_bytes(gzip.compress(name.encode()))
    monkeypatch.setenv("TINYASR_LIBRARY", str(library))

    calls = {"loads": [], "languages": [], "samples": 0, "freed": 0, "models_freed": 0}
    state = {"pending": [], "finished": False}

    class Function:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *args):
            return self.fn(*args)

    def load(data, length, vad, vad_length, error, error_length):
        calls["loads"].append((ctypes.string_at(data, length), ctypes.string_at(vad, vad_length)))
        return 1

    def new(model, language, beam, error, error_length):
        calls["languages"].append(language.decode())
        state.update(pending=[], finished=False)
        return 2

    def push(session, pointer, count):
        calls["samples"] += count

    def finish(session):
        state["pending"] = [
            [
                {"text": "నమస్కారం" if calls["languages"][-1] == "te" else "Hello", "start": 0, "end": .2},
                {"text": "?", "start": .2, "end": .3, "join": True},
            ]
        ]

    def next_piece(session):
        if state["pending"]:
            return json.dumps(state["pending"].pop(0), ensure_ascii=False).encode("utf-8")
        return None

    def free(session):
        calls["freed"] += 1

    def free_model(model):
        calls["models_freed"] += 1

    lib = SimpleNamespace(
        tinyasr_version=Function(lambda: 10),
        tinyasr_load=Function(load),
        tinyasr_free=Function(free_model),
        tinyasr_set_threads=Function(lambda *args: None),
        tinyasr_file_new=Function(new),
        tinyasr_file_push=Function(push),
        tinyasr_file_finish=Function(finish),
        tinyasr_file_next=Function(next_piece),
        tinyasr_file_free=Function(free),
    )
    monkeypatch.setattr(asr.ctypes, "CDLL", lambda path: lib)
    return calls


def test_mocked_transcription_success(client, native):
    status = client.get("/api/asr/status").json()
    assert status["available"] is True
    assert {"te", "en"} <= set(status["languages"])

    for language, expected in (("te", "నమస్కారం?"), ("en", "Hello?")):
        response = client.post(
            "/api/transcribe",
            files={"file": ("question.wav", wav_bytes(0.5, 48000, 2), "audio/wav")},
            data={"language": language},
        )
        assert response.status_code == 200, response.text
        assert response.json() == {"text": expected, "language": language, "duration_ms": 500}

    assert native["languages"] == ["te", "en"]
    assert native["samples"] == 16000
    assert native["freed"] == 2
    assert native["loads"][0] == (b"ta-te-kn-ml.tzf", b"silero_vad.onnx")

    default = client.post(
        "/api/transcribe",
        files={"file": ("question.wav", wav_bytes(), "audio/wav")},
    )
    assert default.status_code == 200
    assert default.json()["language"] == "te"


def test_transcription_validation_and_missing_pack(client, native):
    invalid_language = client.post(
        "/api/transcribe",
        files={"file": ("question.wav", wav_bytes(), "audio/wav")},
        data={"language": "auto"},
    )
    assert invalid_language.status_code == 422

    missing = client.post(
        "/api/transcribe",
        files={"file": ("question.wav", wav_bytes(), "audio/wav")},
        data={"language": "hi"},
    )
    assert missing.status_code == 503
    assert "hi-mr-ur" in missing.json()["detail"]

    empty = client.post(
        "/api/transcribe",
        files={"file": ("question.wav", b"", "audio/wav")},
    )
    assert empty.status_code == 422

    invalid = client.post(
        "/api/transcribe",
        files={"file": ("question.txt", b"not audio", "text/plain")},
    )
    assert invalid.status_code == 415

    too_long = client.post(
        "/api/transcribe",
        files={"file": ("question.wav", wav_bytes(121, 8000), "audio/wav")},
    )
    assert too_long.status_code == 413


@pytest.mark.parametrize(
    "filename,content",
    [
        ("question.webm", b"\x1a\x45\xdf\xa3" + b"webm"),
        ("question.mp3", b"ID3" + b"mp3"),
    ],
)
def test_compressed_audio_decoding(client, native, monkeypatch, filename, content):
    monkeypatch.setattr(asr.shutil, "which", lambda name: "ffmpeg")
    seen = []

    def decode(executable, data, kind):
        seen.append(kind)
        return np.zeros(8000, dtype=np.float32)

    monkeypatch.setattr(asr, "_decode_ffmpeg", decode)
    response = client.post(
        "/api/transcribe",
        files={"file": (filename, content, "application/octet-stream")},
        data={"language": "en"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["duration_ms"] == 500
    assert seen == [filename.rsplit(".", 1)[1]]


def test_native_library_load_failure(client, native, monkeypatch):
    def fail(path):
        raise OSError("missing dependency")

    monkeypatch.setattr(asr.ctypes, "CDLL", fail)
    status = client.get("/api/asr/status").json()
    assert status["available"] is False
    assert "native library" in status["reason"]


def test_new_endpoints_require_api_key(client, monkeypatch):
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "server-test-key")
    assert client.get("/api/asr/status").status_code == 401
    assert client.post("/api/ollama/pull", json={"model": "qwen3.5:4b"}).status_code == 401
    assert client.post(
        "/api/transcribe",
        files={"file": ("question.wav", wav_bytes(), "audio/wav")},
    ).status_code == 401
