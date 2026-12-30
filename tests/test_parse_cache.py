"""Raw parse reuse keyed by file hash, pipeline version, and OCR settings."""
from __future__ import annotations

from core import config
from ingestion.parser import parse_document
from tests.test_workspaces import ALPHA, BETA, env, pdf, upload, workspace  # noqa: F401

import backend.workspaces as ws


CORRECTED = "The corrected observatory records the orbit of Jupiter and its four largest moons."


def _count_parses(monkeypatch):
    calls = []
    current = ws.parse_document

    def counted(path, **kwargs):
        calls.append(str(path))
        return current(path, **kwargs)

    monkeypatch.setattr(ws, "parse_document", counted)
    return calls


def test_duplicate_upload_skips_parse(env, monkeypatch):
    client = env["client"]
    calls = _count_parses(monkeypatch)
    wid = workspace(client)
    content = pdf(ALPHA)

    first = upload(client, wid, ("book.pdf", content)).json()
    assert len(first["documents"]) == 1
    assert len(calls) == 1

    second = upload(client, wid, ("copy.pdf", content)).json()
    assert second["documents"] == []
    assert len(second["duplicates"]) == 1
    assert len(calls) == 1


def test_second_workspace_reuses_raw_parse(env, monkeypatch, tmp_path):
    client, manager = env["client"], env["manager"]
    calls = _count_parses(monkeypatch)
    a, b = workspace(client, "A"), workspace(client, "B")
    content = pdf(ALPHA)

    da = upload(client, a, ("book.pdf", content)).json()["documents"][0]
    db = upload(client, b, ("book.pdf", content)).json()["documents"][0]
    assert da["id"] != db["id"]
    assert len(calls) == 1

    live_path = tmp_path / "live.pdf"
    live_path.write_bytes(content)
    live = parse_document(live_path, ocr=False, extract_images=False)
    cached_pages = manager._load(b).pages[db["id"]]
    assert [page["raw_text"] for page in cached_pages] == [page.raw_text for page in live.pages]
    assert [page["text"] for page in cached_pages] == [page.normalized_text for page in live.pages]


def test_different_ocr_settings_miss_cache(env, monkeypatch):
    client = env["client"]
    calls = _count_parses(monkeypatch)
    a, b = workspace(client, "A"), workspace(client, "B")
    content = pdf(ALPHA)

    monkeypatch.setattr(config, "OCR_DPI", 200)
    upload(client, a, ("book.pdf", content))
    assert len(calls) == 1

    monkeypatch.setattr(config, "OCR_DPI", 300)
    upload(client, b, ("book.pdf", content))
    assert len(calls) == 2

    monkeypatch.setattr(config, "OCR_LANG", "en")
    c = workspace(client, "C")
    upload(client, c, ("book.pdf", content))
    assert len(calls) == 3

    monkeypatch.setattr(config, "OCR_ENGINE", "tesseract")
    d = workspace(client, "D")
    upload(client, d, ("book.pdf", content))
    assert len(calls) == 4

    monkeypatch.setattr(config, "OCR_PREPROCESS", False)
    e = workspace(client, "E")
    upload(client, e, ("book.pdf", content))
    assert len(calls) == 5

    monkeypatch.setattr(config, "OCR_PSM", 3)
    f = workspace(client, "F")
    upload(client, f, ("book.pdf", content))
    assert len(calls) == 6


def test_edited_pages_are_not_reused(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    calls = _count_parses(monkeypatch)
    a, b = workspace(client, "A"), workspace(client, "B")
    content = pdf(ALPHA)

    doc = upload(client, a, ("book.pdf", content)).json()["documents"][0]
    patched = client.patch(
        f"/api/workspaces/{a}/documents/{doc['id']}/pages/1",
        json={"text": CORRECTED},
    )
    assert patched.status_code == 200, patched.text
    assert manager._load(a).pages[doc["id"]][0]["text"] == CORRECTED
    assert manager._load(a).pages[doc["id"]][0]["edited"] is True

    other = upload(client, b, ("book.pdf", content)).json()["documents"][0]
    assert len(calls) == 1
    reused = manager._load(b).pages[other["id"]][0]
    assert reused["text"] == ALPHA
    assert reused.get("edited") is not True
    assert CORRECTED not in reused["text"]
    assert CORRECTED not in reused.get("raw_text", "")

    cached = next(iter(manager._parse_cache.values()))
    assert cached.pages[0].normalized_text == ALPHA
    assert CORRECTED not in cached.pages[0].raw_text
    assert CORRECTED not in cached.pages[0].normalized_text


def test_parse_cache_is_bounded(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    monkeypatch.setattr(ws, "PARSE_CACHE_LIMIT", 2)
    wid = workspace(client)
    upload(client, wid, ("a.pdf", pdf(ALPHA)))
    upload(client, wid, ("b.pdf", pdf(BETA)))
    upload(client, wid, ("c.pdf", pdf("The Gamma secret manuscript is about astronomy.")))
    assert len(manager._parse_cache) == 2
