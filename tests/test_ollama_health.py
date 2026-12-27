"""Offline tests for the default Ollama model and /health model probing."""
from __future__ import annotations

from fastapi.testclient import TestClient

import api.main as m
from core import config


class _FakeStore:
    backend = "faiss"
    total_vectors = 0

    def sources(self):
        return []


class _FakeResponse:
    def __init__(self, payload: object, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


def _patch_health(monkeypatch, *, model: str = "qwen3.5:4b") -> None:
    monkeypatch.setattr(m, "_vector_store", _FakeStore(), raising=False)
    monkeypatch.setattr(m, "_generator", None, raising=False)
    monkeypatch.setattr(m, "GROQ_CONFIGURED", False, raising=False)
    monkeypatch.setattr(m, "OLLAMA_MODEL", model, raising=False)
    monkeypatch.setattr(m, "OLLAMA_BASE_URL", "http://localhost:11434", raising=False)
    monkeypatch.setattr(m, "_ollama_probe_cache", None, raising=False)


def test_default_ollama_model_is_qwen35_4b():
    assert config.OLLAMA_MODEL == "qwen3.5:4b"


def test_health_reports_reachable_when_ollama_is_up_but_model_is_missing(monkeypatch):
    _patch_health(monkeypatch)
    seen_urls: list[str] = []

    def fake_get(url, timeout=None):
        seen_urls.append(url)
        return _FakeResponse({
            "models": [
                {"name": "llama3:latest", "model": "llama3:latest"},
            ]
        })

    monkeypatch.setattr(m.httpx, "get", fake_get)

    resp = TestClient(m.app).get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["ollama_reachable"] is True
    assert body["ollama_model_available"] is False
    assert seen_urls == ["http://localhost:11434/api/tags"]


def test_health_reports_reachable_and_model_available_when_model_is_present(monkeypatch):
    _patch_health(monkeypatch)

    def fake_get(url, timeout=None):
        return _FakeResponse({
            "models": [
                {"name": "llama3:latest", "model": "llama3:latest"},
                {"name": "qwen3.5:4b", "model": "qwen3.5:4b"},
            ]
        })

    monkeypatch.setattr(m.httpx, "get", fake_get)

    resp = TestClient(m.app).get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["ollama_reachable"] is True
    assert body["ollama_model_available"] is True


def test_health_checks_the_configured_model_name(monkeypatch):
    _patch_health(monkeypatch, model="local-custom:1b")

    def fake_get(url, timeout=None):
        return _FakeResponse({
            "models": [
                {"name": "qwen3.5:4b", "model": "qwen3.5:4b"},
                {"name": "local-custom:1b", "model": "local-custom:1b"},
            ]
        })

    monkeypatch.setattr(m.httpx, "get", fake_get)

    body = TestClient(m.app).get("/health").json()

    assert body["ollama_reachable"] is True
    assert body["ollama_model_available"] is True


def test_health_reports_unreachable_when_tags_probe_fails(monkeypatch):
    _patch_health(monkeypatch)

    def fake_get(url, timeout=None):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(m.httpx, "get", fake_get)

    body = TestClient(m.app).get("/health").json()

    assert body["ollama_reachable"] is False
    assert body["ollama_model_available"] is False
