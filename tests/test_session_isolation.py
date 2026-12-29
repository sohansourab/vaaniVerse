"""Per-browser workspace isolation for a shared Tailscale Funnel link."""
from __future__ import annotations

import hashlib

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
