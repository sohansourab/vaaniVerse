"""PDF source rendering, OCR review, and isolated page re-indexing."""
from __future__ import annotations

import base64
import json

import numpy as np
import pymupdf
import pytest

import backend.workspaces as ws
from ingestion.parser import parse_document
from tests.test_workspaces import ALPHA, BETA, GAMMA, ask, env, pdf, upload, vector, workspace  # noqa: F401


PNG = b"\x89PNG\r\n\x1a\n"
CORRECTED = "The corrected observatory records the orbit of Jupiter and its four largest moons."


def pages_url(wid, doc_id):
    return f"/api/workspaces/{wid}/documents/{doc_id}/pages"


def test_render_page_and_list_pages(env):
    client = env["client"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA, BETA, ""))).json()["documents"][0]
    url = pages_url(wid, doc["id"])

    response = client.get(f"{url}/2")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["workspace_id"] == wid
    assert body["doc_id"] == doc["id"]
    assert body["page_number"] == 2
    assert body["total_pages"] == 3
    assert body["text"] == BETA
    prefix, encoded = body["image"].split(",", 1)
    assert prefix == "data:image/png;base64"
    image = base64.b64decode(encoded)
    assert image.startswith(PNG)
    pixmap = pymupdf.Pixmap(image)
    assert (pixmap.width, pixmap.height) == (body["image_width"], body["image_height"])

    raw = client.get(f"{url}/2", params={"format": "png"})
    assert raw.status_code == 200
    assert raw.headers["content-type"] == "image/png"
    assert raw.content.startswith(PNG)

    text_only = client.get(f"{url}/2", params={"format": "text"}).json()
    assert text_only["text"] == BETA
    assert "image" not in text_only

    listed = client.get(url)
    assert listed.status_code == 200
    listing = listed.json()
    assert [p["page_number"] for p in listing["pages"]] == [1, 2, 3]
    assert listing["pages"][0]["char_count"] == len(ALPHA)
    assert listing["pages"][0]["ocr_used"] is False
    assert listing["pages"][0]["needs_review"] is False
    assert listing["pages"][2]["warnings"] == ["empty"]
    assert listing["flagged_count"] == 1
    assert all("text" not in p and "image" not in p for p in listing["pages"])


def test_cited_passage_highlights(env):
    client = env["client"]
    wid = workspace(client)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 80), ALPHA[:40], fontsize=11)
    page.insert_text((50, 120), "Unrelated footer text appears here.", fontsize=11)
    content = document.tobytes()
    document.close()
    doc = upload(client, wid, ("highlight.pdf", content)).json()["documents"][0]
    manager = env["manager"]
    chunk = manager._load(wid).index.catalog()[0]

    # Narrow the stored citation to verify that only the cited line is highlighted.
    url = f"{pages_url(wid, doc['id'])}/1"
    body = client.get(url, params={"chunk_id": chunk["chunk_id"]}).json()
    assert body["highlights"]
    for rect in body["highlights"]:
        assert 0 <= rect["x"] < 1 and 0 <= rect["y"] < 1
        assert 0 < rect["width"] <= 1 and 0 < rect["height"] <= 1

    with pymupdf.open(stream=content, filetype="pdf") as original:
        page = original[0]
        highlights = ws.passage_highlights(page, ALPHA[:40])
        assert len(highlights) == 1
        assert highlights[0]["y"] < 100 / page.rect.height
        page.set_rotation(90)
        rotated = ws.passage_highlights(page, ALPHA[:40])
        assert len(rotated) == 1
        assert rotated[0]["height"] > rotated[0]["width"]


@pytest.mark.parametrize("page", [0, -1, 3, 999])
def test_out_of_range_pages_return_404(env, page):
    client = env["client"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA, BETA))).json()["documents"][0]
    url = f"{pages_url(wid, doc['id'])}/{page}"
    assert client.get(url).status_code == 404
    assert client.get(url, params={"format": "png"}).status_code == 404
    assert client.patch(url, json={"text": CORRECTED}).status_code == 404


def test_page_endpoints_enforce_workspace_isolation(env):
    client, manager = env["client"], env["manager"]
    a, b = workspace(client, "A"), workspace(client, "B")
    upload(client, a, ("alpha.pdf", pdf(ALPHA)))
    private = upload(client, b, ("private.pdf", pdf(GAMMA))).json()["documents"][0]

    for wid in (a, "0" * 32, "invalid"):
        url = pages_url(wid, private["id"])
        assert client.get(url).status_code == 404
        assert client.get(f"{url}/1").status_code == 404
        assert client.get(f"{url}/1", params={"format": "png"}).status_code == 404
        assert client.get(f"{url}/1", params={"format": "text"}).status_code == 404
        assert client.patch(f"{url}/1", json={"text": CORRECTED}).status_code == 404

    assert manager._load(b).pages[private["id"]][0]["text"] == GAMMA

    assert client.delete(f"/api/workspaces/{b}/documents/{private['id']}").status_code == 200
    assert client.get(f"{pages_url(b, private['id'])}/1").status_code == 404


def test_ocr_quality_flags_and_review(env, monkeypatch):
    client = env["client"]

    def parsed_with_ocr(path, **kwargs):
        parsed = parse_document(path, ocr=False)
        parsed.pages[0].metadata.update(ocr_engine="tesseract", ocr_confidence=0.42)
        parsed.pages[1].metadata.update(ocr_engine="easyocr", ocr_confidence=0.96)
        parsed.pages[2].normalized_text = "eTqdüT‡ m≥T¢ nD>∑TqT? ü‡≥¢∑"
        return parsed

    monkeypatch.setattr(ws, "parse_document", parsed_with_ocr)
    wid = workspace(client)
    doc = upload(client, wid, ("scan.pdf", pdf(ALPHA, BETA, GAMMA))).json()["documents"][0]
    url = pages_url(wid, doc["id"])
    listing = client.get(url).json()
    first, second, third = listing["pages"]
    assert first["ocr_used"] and first["low_confidence"] and first["needs_review"]
    assert second["ocr_used"] and not second["needs_review"]
    assert third["garbled"] and third["needs_review"]
    assert listing["flagged_count"] == 2

    detail = client.get(f"{url}/1").json()
    assert detail["ocr_confidence"] == pytest.approx(0.42)

    saved = client.patch(f"{url}/1", json={"text": CORRECTED})
    assert saved.status_code == 200, saved.text
    assert saved.json()["edited"] is True
    assert saved.json()["needs_review"] is False
    assert client.get(url).json()["flagged_count"] == 1


def test_patch_reindexes_only_target_page_and_persists(env, monkeypatch):
    client, manager, root = env["client"], env["manager"], env["root"]
    a, b = workspace(client, "A"), workspace(client, "B")
    shared = pdf(ALPHA, BETA)
    doc, other = upload(
        client, a, ("book.pdf", shared), ("other.pdf", pdf(GAMMA))
    ).json()["documents"]
    foreign = upload(client, b, ("book.pdf", shared)).json()["documents"][0]

    before = manager._load(a).index
    before_records = [dict(r) for r in before.catalog()]
    before_vectors = before._store._index.reconstruct_n(0, before.total_vectors).copy()
    foreign_info = (root / b / "workspace.json").read_bytes()
    original_pdf = (root / a / "pdfs" / f"{doc['id']}.pdf").read_bytes()

    embedded = []

    def track(chunks, **kwargs):
        embedded.extend((c.metadata["page_number"], c.text) for c in chunks)
        return np.vstack([vector(c.text) for c in chunks])

    monkeypatch.setattr(ws, "embed_chunks", track)
    url = pages_url(a, doc["id"])
    response = client.patch(f"{url}/1", json={"text": CORRECTED})
    assert response.status_code == 200, response.text
    assert response.json()["text"] == CORRECTED
    assert embedded == [(1, CORRECTED)]

    restarted = ws.WorkspaceManager(root)
    state = restarted._load(a)
    records = state.index.catalog()
    assert state.pages[doc["id"]][0]["text"] == CORRECTED
    assert state.pages[doc["id"]][1]["text"] == BETA
    assert all(r["text"] != ALPHA for r in records)

    after_vectors = state.index._store._index.reconstruct_n(0, state.index.total_vectors)
    after = {r["chunk_id"]: (r, after_vectors[i]) for i, r in enumerate(records)}
    for i, record in enumerate(before_records):
        if record["doc_id"] == doc["id"] and record["page_number"] == 1:
            continue
        assert after[record["chunk_id"]][0] == record
        np.testing.assert_array_equal(after[record["chunk_id"]][1], before_vectors[i])

    lexical = state.index._bm25_index()
    assert lexical.search("observatory")
    assert not lexical.search("granite")
    assert state.documents[other["id"]] == other

    result = ask(client, a, "What does the observatory record about Jupiter?", top_k=1)
    assert result.status_code == 200, result.text
    source = result.json()["sources_used"][0]
    assert source["text"] == CORRECTED
    assert source["doc_id"] == doc["id"] and source["page_number"] == 1

    assert (root / b / "workspace.json").read_bytes() == foreign_info
    assert client.get(f"{pages_url(b, foreign['id'])}/1").json()["text"] == ALPHA
    assert (root / a / "pdfs" / f"{doc['id']}.pdf").read_bytes() == original_pdf


def test_patch_failure_and_validation_preserve_index(env, monkeypatch):
    client, manager, root = env["client"], env["manager"], env["root"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA))).json()["documents"][0]
    url = f"{pages_url(wid, doc['id'])}/1"
    revision = json.loads((root / wid / "workspace.json").read_text(encoding="utf-8"))["revision"]

    for payload in ({}, {"text": 12}, {"text": None}, {"text": CORRECTED, "extra": 1}):
        assert client.patch(url, json=payload).status_code == 422

    def fail(*args, **kwargs):
        raise RuntimeError("embedding failed")

    monkeypatch.setattr(ws, "embed_chunks", fail)
    with pytest.raises(RuntimeError, match="embedding failed"):
        manager.update_page(wid, doc["id"], 1, CORRECTED)
    assert json.loads((root / wid / "workspace.json").read_text(encoding="utf-8"))["revision"] == revision
    assert client.get(url, params={"format": "text"}).json()["text"] == ALPHA

    monkeypatch.setattr(ws, "embed_chunks", lambda chunks, **kw: np.vstack([vector(c.text) for c in chunks]))
    cleared = client.patch(url, json={"text": ""})
    assert cleared.status_code == 200
    assert cleared.json()["document"]["total_chunks"] == 0
    assert manager._load(wid).index.total_vectors == 0
    assert not manager._load(wid).index._bm25_index().search("granite")

    restored = client.patch(url, json={"text": CORRECTED})
    assert restored.status_code == 200
    assert manager._load(wid).index.total_vectors == 1

    mixed = "The river supplies water. ఈ నది పొలాలకు నీరు అందిస్తుంది."
    bilingual = client.patch(url, json={"text": mixed})
    assert bilingual.status_code == 200
    assert bilingual.json()["text"] == mixed
    assert manager._load(wid).index.catalog()[0]["text"] == mixed


def _count_rasterize(monkeypatch):
    calls = []
    original = pymupdf.Page.get_pixmap

    def tracked(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", tracked)
    return calls


def test_page_png_cache_hit_skips_rasterize(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA, BETA))).json()["documents"][0]
    renders = _count_rasterize(monkeypatch)

    first = manager.get_page(wid, doc["id"], 1, include_image=True)
    second = manager.get_page(wid, doc["id"], 1, include_image=True)
    assert first["image"] == second["image"]
    assert (first["image_width"], first["image_height"]) == (
        second["image_width"], second["image_height"]
    )
    assert renders == [1]
    assert manager._png_cache
    key = next(iter(manager._png_cache))
    assert key[0] == str(manager.root)
    assert key[1] == wid
    assert key[2] == doc["id"]
    assert key[3] == 1
    assert key[4] == key[5]
    cached = manager._png_cache[key]
    assert cached.png.startswith(PNG)
    assert "highlights" not in cached.__dict__

    raw = manager.get_page(wid, doc["id"], 1, include_image=True, raw_image=True)
    assert raw == cached.png
    assert renders == [1]

    text_only = manager.get_page(wid, doc["id"], 1, include_image=False)
    assert "image" not in text_only
    assert renders == [1]


def test_page_png_cache_invalidates_after_edit_and_delete(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA, BETA))).json()["documents"][0]
    renders = _count_rasterize(monkeypatch)

    manager.get_page(wid, doc["id"], 1, include_image=True)
    manager.get_page(wid, doc["id"], 2, include_image=True)
    assert renders == [1, 1]
    manager.get_page(wid, doc["id"], 1, include_image=True)
    assert renders == [1, 1]

    saved = client.patch(
        f"{pages_url(wid, doc['id'])}/1", json={"text": CORRECTED}
    )
    assert saved.status_code == 200, saved.text
    assert manager._cached_page_png(
        wid, doc["id"], 1, manager.path(wid) / "pdfs" / f"{doc['id']}.pdf"
    ) is None
    edited = manager.get_page(wid, doc["id"], 1, include_image=True)
    assert edited["text"] == CORRECTED
    assert renders == [1, 1, 1]
    manager.get_page(wid, doc["id"], 2, include_image=True)
    assert renders == [1, 1, 1]

    assert client.delete(f"/api/workspaces/{wid}/documents/{doc['id']}").status_code == 200
    assert not any(key[2] == doc["id"] for key in manager._png_cache)
    assert client.get(f"{pages_url(wid, doc['id'])}/1").status_code == 404


def test_page_png_cache_keys_are_isolated(env, monkeypatch, tmp_path):
    client, manager = env["client"], env["manager"]
    a, b = workspace(client, "A"), workspace(client, "B")
    shared = pdf(ALPHA, BETA)
    doc_a = upload(client, a, ("book.pdf", shared)).json()["documents"][0]
    doc_b = upload(client, b, ("book.pdf", shared)).json()["documents"][0]
    renders = _count_rasterize(monkeypatch)

    manager.get_page(a, doc_a["id"], 1, include_image=True)
    manager.get_page(a, doc_a["id"], 2, include_image=True)
    manager.get_page(b, doc_b["id"], 1, include_image=True)
    assert renders == [1, 1, 1]

    keys = list(manager._png_cache)
    assert len(keys) == 3
    assert {key[0] for key in keys} == {str(manager.root)}
    assert {(key[1], key[2], key[3]) for key in keys} == {
        (a, doc_a["id"], 1),
        (a, doc_a["id"], 2),
        (b, doc_b["id"], 1),
    }
    zooms = {key[4:] for key in keys}
    assert all(len(pair) == 2 and pair[0] == pair[1] for pair in zooms)

    other = ws.WorkspaceManager(tmp_path / "other-root")
    other_wid = other.create("Other")["id"]
    other_doc = uuid_upload(other, other_wid, shared)
    other.get_page(other_wid, other_doc, 1, include_image=True)
    assert renders == [1, 1, 1, 1]
    assert all(key[0] == str(other.root) for key in other._png_cache)
    assert str(manager.root) not in {key[0] for key in other._png_cache}
    assert manager._cached_page_png(
        a, doc_a["id"], 1, manager.path(a) / "pdfs" / f"{doc_a['id']}.pdf"
    ) is not None
    assert other._cached_page_png(
        a, doc_a["id"], 1, manager.path(a) / "pdfs" / f"{doc_a['id']}.pdf"
    ) is None

    manager.get_page(a, doc_a["id"], 1, include_image=True)
    assert renders == [1, 1, 1, 1]


def uuid_upload(manager, wid, content):
    doc_id = "a" * 32
    path = manager.stage(wid, doc_id)
    path.write_bytes(content)
    document, duplicate = manager._index_upload(
        wid, {"id": doc_id, "filename": "book.pdf"}, lambda *args, **kwargs: None
    )
    assert duplicate is False
    return document["id"]


def test_page_png_cache_misses_when_pdf_is_replaced(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA))).json()["documents"][0]
    path = manager.path(wid) / "pdfs" / f"{doc['id']}.pdf"
    renders = _count_rasterize(monkeypatch)

    first = manager.get_page(wid, doc["id"], 1, include_image=True, raw_image=True)
    assert renders == [1]
    path.write_bytes(pdf(BETA))
    second = manager.get_page(wid, doc["id"], 1, include_image=True, raw_image=True)
    assert renders == [1, 1]
    assert first != second


def test_page_png_cache_evicts_lru_pages(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    monkeypatch.setattr(ws, "PAGE_PNG_CACHE_MAX_PAGES", 1)
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA, BETA))).json()["documents"][0]
    renders = _count_rasterize(monkeypatch)

    manager.get_page(wid, doc["id"], 1, include_image=True)
    manager.get_page(wid, doc["id"], 2, include_image=True)
    assert len(manager._png_cache) == 1
    manager.get_page(wid, doc["id"], 1, include_image=True)
    assert renders == [1, 1, 1]


def test_cached_png_still_computes_citation_highlights(env, monkeypatch):
    client, manager = env["client"], env["manager"]
    wid = workspace(client)
    doc = upload(client, wid, ("book.pdf", pdf(ALPHA))).json()["documents"][0]
    chunk = manager._load(wid).index.catalog()[0]
    renders = _count_rasterize(monkeypatch)

    plain = manager.get_page(wid, doc["id"], 1, include_image=True)
    cited = manager.get_page(
        wid, doc["id"], 1, include_image=True, chunk_id=chunk["chunk_id"]
    )
    assert renders == [1]
    assert cited["image"] == plain["image"]
    assert cited["highlights"]
    assert plain["highlights"] == []
