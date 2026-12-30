"""Per-browser workspace isolation for a shared Tailscale Funnel link."""
from __future__ import annotations

import hashlib
import threading
import time

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

import backend.main as api
import backend.workspaces as ws
from core import security
from ingestion.parser import parse_document
from retrieval.embeddings import EMBEDDING_DIM
from retrieval.hybrid import tokenize


def pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def vector(text: str) -> np.ndarray:
    result = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    result[0] = 8.0
    for token in tokenize(text):
        digest = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "little")
        result[1 + digest % (EMBEDDING_DIM - 1)] += 1.0
    return result / np.linalg.norm(result)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("V2_SESSION_ISOLATION", "on")
    monkeypatch.setenv("V2_QUERY_EXPANSION", "off")
    monkeypatch.delenv("V2_PUBLIC_DEMO", raising=False)
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "")
    monkeypatch.setattr(ws, "parse_document", lambda path, **kw: parse_document(path, ocr=False))
    monkeypatch.setattr(
        ws, "embed_chunks",
        lambda chunks, **kw: np.vstack([vector(c.text) for c in chunks]),
    )
    monkeypatch.setattr(ws, "embed_query", lambda text: vector(text))
    monkeypatch.setattr(ws.VectorStore, "_reranking_active", staticmethod(lambda: False))
    root = tmp_path / "workspaces"
    owner = ws.WorkspaceManager(root)
    owner_id = owner.create("Owner library")["id"]
    app = api.create_app(root)
    return {"app": app, "root": root, "owner_id": owner_id}


def test_two_session_cookies_cannot_see_each_others_workspaces(isolated):
    app = isolated["app"]
    owner_id = isolated["owner_id"]
    with TestClient(app) as first, TestClient(app) as second:
        created = first.post("/api/workspaces", json={"name": "Visitor A"})
        assert created.status_code == 201, created.text
        wid = created.json()["id"]
        uploaded = first.post(
            f"/api/workspaces/{wid}/documents",
            files=[("files", ("alpha.pdf", pdf("The Alpha temple has granite pillars."), "application/pdf"))],
        )
        assert uploaded.status_code == 200, uploaded.text
        doc_id = uploaded.json()["documents"][0]["id"]

        first_cookie = first.cookies.get("vv_session")
        second_list = second.get("/api/workspaces")
        assert second_list.status_code == 200
        assert second_list.json() == {"workspaces": []}
        second_cookie = second.cookies.get("vv_session")
        assert first_cookie and second_cookie and first_cookie != second_cookie

        assert second.get(f"/api/workspaces/{wid}/documents").status_code == 404
        assert second.get(f"/api/workspaces/{wid}/documents/{doc_id}/pages").status_code == 404
        assert second.post(
            f"/api/workspaces/{wid}/ask",
            json={"question": "What does the temple use?"},
        ).status_code == 404
        assert second.get(f"/api/workspaces/{owner_id}/documents").status_code == 404

        visible = first.get("/api/workspaces").json()["workspaces"]
        assert [item["id"] for item in visible] == [wid]
        assert first.get(f"/api/workspaces/{owner_id}/documents").status_code == 404

        assert (isolated["root"] / "sessions" / first_cookie / wid / "workspace.json").is_file()
        assert not (isolated["root"] / wid).exists()


def test_invalid_session_cookie_cannot_escape_the_session_directory(isolated):
    with TestClient(isolated["app"]) as client:
        client.cookies.set("vv_session", "../" + isolated["owner_id"])
        response = client.get("/api/workspaces")
        assert response.status_code == 200
        assert response.json() == {"workspaces": []}
        issued = response.cookies.get("vv_session")
        assert issued and api.SESSION_RE.fullmatch(issued)
        assert issued != isolated["owner_id"]
        assert not (isolated["root"] / isolated["owner_id"] / "sessions").exists()


def test_public_demo_skips_the_owner_api_key(isolated, monkeypatch):
    monkeypatch.setattr(security, "VANIVERSE_API_KEY", "owner-secret")
    with TestClient(isolated["app"]) as client:
        assert client.get("/api/workspaces").status_code == 401
        monkeypatch.setenv("V2_PUBLIC_DEMO", "on")
        assert client.get("/api/workspaces").status_code == 200


def _session_dirs(root):
    sessions = root / "sessions"
    if not sessions.is_dir():
        return []
    return [path for path in sessions.iterdir() if path.is_dir()]


def test_returning_cookie_reloads_workspace_after_manager_eviction(isolated, monkeypatch):
    monkeypatch.setattr(api, "SESSION_IDLE_TTL_SECONDS", 0)
    app = isolated["app"]
    with TestClient(app) as client:
        created = client.post("/api/workspaces", json={"name": "Persisted"})
        assert created.status_code == 201, created.text
        wid = created.json()["id"]
        cookie = client.cookies.get("vv_session")
        assert cookie and api.SESSION_RE.fullmatch(cookie)
        session_dir = isolated["root"] / "sessions" / cookie
        assert (session_dir / wid / "workspace.json").is_file()

        listed = client.get("/api/workspaces")
        assert listed.status_code == 200
        assert [item["id"] for item in listed.json()["workspaces"]] == [wid]
        assert cookie in app.state.session_managers

        with TestClient(app) as other:
            other.get("/api/workspaces")
        assert cookie not in app.state.session_managers
        assert session_dir.is_dir()
        assert (session_dir / wid / "workspace.json").is_file()

        again = client.get("/api/workspaces")
        assert again.status_code == 200
        assert [item["id"] for item in again.json()["workspaces"]] == [wid]
        assert client.cookies.get("vv_session") == cookie


def test_two_cookies_stay_isolated_after_manager_eviction(isolated, monkeypatch):
    monkeypatch.setattr(api, "SESSION_IDLE_TTL_SECONDS", 0)
    app = isolated["app"]
    with TestClient(app) as first, TestClient(app) as second:
        created = first.post("/api/workspaces", json={"name": "Visitor A"})
        assert created.status_code == 201, created.text
        wid = created.json()["id"]
        first_cookie = first.cookies.get("vv_session")

        second_list = second.get("/api/workspaces")
        assert second_list.status_code == 200
        assert second_list.json() == {"workspaces": []}
        second_cookie = second.cookies.get("vv_session")
        assert first_cookie and second_cookie and first_cookie != second_cookie
        assert second.get(f"/api/workspaces/{wid}/documents").status_code == 404

        visible = first.get("/api/workspaces").json()["workspaces"]
        assert [item["id"] for item in visible] == [wid]
        assert first.cookies.get("vv_session") == first_cookie


def test_background_job_manager_is_not_evicted(isolated, monkeypatch):
    monkeypatch.setattr(api, "SESSION_IDLE_TTL_SECONDS", 0)
    monkeypatch.setattr(api, "SESSION_MANAGER_LIMIT", 1)
    started = threading.Event()
    release = threading.Event()
    original = ws.parse_document

    def blocked(path, **kwargs):
        started.set()
        assert release.wait(timeout=15)
        return original(path, **kwargs)

    monkeypatch.setattr(ws, "parse_document", blocked)
    app = isolated["app"]
    with TestClient(app) as owner, TestClient(app) as other:
        wid = owner.post("/api/workspaces", json={"name": "Busy"}).json()["id"]
        cookie = owner.cookies.get("vv_session")
        uploaded = owner.post(
            f"/api/workspaces/{wid}/documents",
            files=[("files", ("alpha.pdf", pdf("The Alpha temple has granite pillars."), "application/pdf"))],
            params={"background": "true"},
        )
        assert uploaded.status_code == 202, uploaded.text
        job_id = uploaded.json()["id"]
        assert started.wait(timeout=10)

        other.get("/api/workspaces")
        assert cookie in app.state.session_managers
        polled = owner.get(f"/api/workspaces/{wid}/jobs/{job_id}")
        assert polled.status_code == 200, polled.text
        assert polled.json()["status"] in {"queued", "running"}

        release.set()
        deadline = time.time() + 20
        job = polled.json()
        while time.time() < deadline:
            job = owner.get(f"/api/workspaces/{wid}/jobs/{job_id}").json()
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert job["status"] == "completed", job


def test_cookie_less_workspace_reads_do_not_create_session_directories(isolated):
    app = isolated["app"]
    root = isolated["root"]
    before_dirs = len(_session_dirs(root))
    before_managers = len(app.state.session_managers)
    issued = set()
    with TestClient(app) as client:
        for _ in range(50):
            client.cookies.clear()
            response = client.get("/api/workspaces")
            assert response.status_code == 200
            assert response.json() == {"workspaces": []}
            cookie = response.cookies.get("vv_session")
            assert cookie and api.SESSION_RE.fullmatch(cookie)
            issued.add(cookie)
    assert len(issued) == 50
    assert len(_session_dirs(root)) == before_dirs
    assert len(app.state.session_managers) == before_managers
    assert not (root / "sessions").exists() or _session_dirs(root) == []


def test_invalid_cookie_still_mints_a_new_session_id(isolated):
    with TestClient(isolated["app"]) as client:
        client.cookies.set("vv_session", "not-a-valid-session")
        response = client.get("/api/workspaces")
        assert response.status_code == 200
        assert response.json() == {"workspaces": []}
        issued = response.cookies.get("vv_session")
        assert issued and api.SESSION_RE.fullmatch(issued)
        assert issued != "not-a-valid-session"
        assert not (isolated["root"] / "sessions" / issued).exists()
