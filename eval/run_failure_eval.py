#!/usr/bin/env python3
"""Run the recurring VāṇiVerse failure-mode eval.

Usage:
    python eval/run_failure_eval.py --repo . --out eval/failure_baseline.json
    python eval/run_failure_eval.py --repo . --live --ocr --generate --out eval/failure_after.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path


def _load_cases(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _pass(case_id: str, ok: bool, detail: dict) -> dict:
    return {"id": case_id, "pass": bool(ok), **detail}


def _frontend_error_message(data, status: int, api_js: str) -> str:
    """Reproduce frontend-v2/src/api.js errorFrom() for contract scoring."""
    message = f"Request failed ({status})."
    unreachable = "Cannot reach the local VāṇiVerse backend. Check that it is running."
    if "Cannot reach the local" in api_js and not data and status >= 500:
        # Current api.js maps any non-JSON 5xx to the unreachable-backend string.
        if 'if (!data && status >= 500)' in api_js and unreachable in api_js:
            # After a fix, HTML 502 should use a generation/proxy message instead.
            html_branch = re.search(
                r"status >= 500[\s\S]{0,240}Cannot reach the local",
                api_js,
            )
            proxy_branch = (
                "502" in api_js
                and (
                    "timed out" in api_js.lower()
                    or "generation failed" in api_js.lower()
                    or "upstream" in api_js.lower()
                    or "proxy" in api_js.lower()
                )
            )
            if html_branch and not proxy_branch:
                message = unreachable
            elif proxy_branch:
                message = "Answer generation failed or timed out. Try again."
            else:
                message = unreachable
    elif isinstance(data, dict) and isinstance(data.get("detail"), str):
        message = data["detail"]
    return message


def _copy_workspace(src: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return dest


ASSET_ROOT = Path(os.getenv("VAANIVERSE_EVAL_ASSETS", r"C:\Users\sohansourab27\Downloads\vaaniVerse"))


def _asset_repo(repo: Path) -> Path:
    marker = repo / "workspaces" / "f57a4e09a92b48dba4dc6a6cfcb9482c" / "workspace.json"
    if marker.is_file():
        return repo
    fallback = ASSET_ROOT / "workspaces" / "f57a4e09a92b48dba4dc6a6cfcb9482c" / "workspace.json"
    if fallback.is_file():
        return ASSET_ROOT
    return repo


def _pdf_paths(repo: Path) -> dict[str, Path]:
    assets = _asset_repo(repo)
    tmp = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "vaaniVerse-ingest-bench"
    scan = tmp / "scan_1page.pdf"
    book = tmp / "Who_Am_I_Telugu.pdf"
    if not scan.is_file():
        scan = assets / "workspaces" / "f57a4e09a92b48dba4dc6a6cfcb9482c" / "pdfs" / "37261d122caa45f6a916ea3f202139fd.pdf"
    if not book.is_file():
        book = assets / "data" / "documents" / "Who_Am_I_Telugu.pdf"
    newspaper = (
        assets / "workspaces" / "sessions" / "aa11bb22cc33dd44ee55ff6677889900"
        / "77aa31edecda4ede9a2248ee7dc774f5" / "pdfs" / "def5e5aca0c649c99b68fb20759d5fbc.pdf"
    )
    return {"scan": scan, "book": book, "newspaper": newspaper}


def run_offline(repo: Path, spec: dict) -> list[dict]:
    api_js = _read(repo / "frontend-v2" / "src" / "api.js")
    app_jsx = _read(repo / "frontend-v2" / "src" / "App.jsx")
    main_py = _read(repo / "backend" / "main.py")
    gen_py = _read(repo / "reasoning" / "generator.py")
    ocr_py = _read(repo / "ingestion" / "ocr.py")
    results = []

    # Tenglish mangling
    sys.path.insert(0, str(repo))
    from ingestion.normalizer import normalize  # noqa: E402

    q = "Ee paper lo banglore tech & startup news ki sambandhinchina mukhyamaina vishayalu emiti?"
    normalized = normalize(q, transliterate=True)
    mangled = ("startup" not in normalized.lower()) and ("banglore" not in normalized.lower())
    results.append(_pass(
        "ret_tenglish_transliteration_mangles",
        mangled,
        {"normalized": normalized, "note": "Informational: transliteration still mangles Latin keywords."},
    ))

    # num_predict default
    m = re.search(r"max_tokens:\s+int\s+=\s+(\d+)", gen_py)
    default_tokens = int(m.group(1)) if m else 0
    groq_default = 1024
    gm = re.search(r'GROQ_MAX_TOKENS.*?,\s*"(\d+)"', _read(repo / "core" / "config.py"))
    if gm:
        groq_default = int(gm.group(1))
    results.append(_pass(
        "gen_num_predict_config",
        default_tokens >= 1536,
        {"ollama_default_max_tokens": default_tokens, "groq_max_tokens_default": groq_default},
    ))

    timeout_m = re.search(r"_DEFAULT_LLM_TIMEOUT_S\s*=\s*([0-9.]+)", gen_py)
    timeout_s = float(timeout_m.group(1)) if timeout_m else 120.0
    ask_timeout_m = re.search(r"OllamaProvider\([^)]*timeout\s*=\s*([0-9.]+)", main_py)
    env_timeout = os.getenv("LLM_TIMEOUT_S")
    if ask_timeout_m:
        effective_timeout = float(ask_timeout_m.group(1))
    elif env_timeout:
        effective_timeout = float(env_timeout)
    else:
        effective_timeout = timeout_s
    ask_budget = float((spec.get("thresholds") or {}).get("ask_timeout_s") or 105)
    results.append(_pass(
        "ask_llm_timeout_budget",
        effective_timeout <= ask_budget,
        {
            "default_llm_timeout_s": timeout_s,
            "ask_ollama_timeout_s": float(ask_timeout_m.group(1)) if ask_timeout_m else None,
            "effective_llm_timeout_s": effective_timeout,
        },
    ))

    html_msg = _frontend_error_message(None, 502, api_js)
    unreachable = "Cannot reach the local VāṇiVerse backend. Check that it is running."
    results.append(_pass(
        "ask_frontend_html_502",
        html_msg != unreachable,
        {"html_502_message": html_msg},
    ))

    ask_timeout = (
        "AbortSignal" in api_js
        or "AbortController" in api_js
        or "timeout" in api_js.lower() and "/ask" in app_jsx
    )
    # request() currently has no timeout; pull/transcribe accept an optional signal.
    request_fn = api_js.split("export async function request", 1)[-1].split("export function", 1)[0]
    ask_fetch_has_timeout = (
        "AbortSignal" in request_fn
        or "AbortController" in request_fn
        or "signal" in request_fn
        or "timeout" in request_fn.lower()
    )
    results.append(_pass(
        "ask_frontend_timeout",
        ask_fetch_has_timeout,
        {"request_has_abort_or_timeout": ask_fetch_has_timeout, "ask_uses_request": "/ask" in app_jsx},
    ))

    health_ok = '@router.get("/health")' in main_py
    frontend_uses_ollama_status = '/ollama/status' in app_jsx
    results.append(_pass(
        "api_health_route",
        health_ok and frontend_uses_ollama_status,
        {
            "backend_health": health_ok,
            "frontend_polls_ollama_status": frontend_uses_ollama_status,
            "frontend_polls_health": "/health" in app_jsx or "/health" in api_js,
        },
    ))

    string_calls = ocr_py.count("image_to_string")
    data_calls = ocr_py.count("image_to_data")
    results.append(_pass(
        "ocr_tesseract_single_pass",
        string_calls == 0 and data_calls >= 1,
        {"image_to_string_mentions": string_calls, "image_to_data_mentions": data_calls},
    ))
    return results


def run_api_contract(repo: Path) -> list[dict]:
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from fastapi.testclient import TestClient
    from backend.main import create_app

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(Path(tmp) / "workspaces")
        with TestClient(app) as client:
            health = client.get("/api/health")
            ollama = client.get("/api/ollama/status")
            results.append(_pass(
                "api_health_route_live",
                health.status_code == 200 and health.json().get("status") == "ok" and ollama.status_code == 200,
                {"health": health.status_code, "ollama_status": ollama.status_code, "health_body": health.json()},
            ))

            created = client.post("/api/workspaces", json={"name": "eval"})
            wid = created.json()["id"]
            extra = client.post(
                f"/api/workspaces/{wid}/ask",
                json={"question": "hello", "provider": "groq", "unsupported_byok": True},
            )
            groq_missing = client.post(
                f"/api/workspaces/{wid}/ask",
                json={"question": "hello", "provider": "groq"},
            )
            results.append(_pass(
                "api_groq_extra_field_422",
                extra.status_code == 422,
                {"extra_status": extra.status_code, "missing_key_status": groq_missing.status_code},
            ))
    return results


def run_session_isolation(repo: Path) -> list[dict]:
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import numpy as np
    import pymupdf
    from fastapi.testclient import TestClient
    import backend.main as api
    import backend.workspaces as ws
    from retrieval.embeddings import EMBEDDING_DIM

    def pdf(text: str) -> bytes:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), text)
        data = doc.tobytes()
        doc.close()
        return data

    def fake_embed(chunks, **_kw):
        rows = []
        for chunk in chunks:
            vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            vec[0] = 1.0
            rows.append(vec)
        return np.vstack(rows)

    os.environ["V2_SESSION_ISOLATION"] = "on"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "workspaces"
        # Patch isolation flag reader by env; create_app reads env at request time.
        app = api.create_app(root)
        original_embed = ws.embed_chunks
        original_query = ws.embed_query
        ws.embed_chunks = fake_embed
        ws.embed_query = lambda text: fake_embed([type("C", (), {"text": text})()])[0]
        try:
            with TestClient(app) as first, TestClient(app) as second:
                created = first.post("/api/workspaces", json={"name": "A"})
                wid = created.json()["id"]
                first.post(
                    f"/api/workspaces/{wid}/documents",
                    files=[("files", ("a.pdf", pdf("Alpha temple granite pillars."), "application/pdf"))],
                )
                second_list = second.get("/api/workspaces").json()
                leaked = second.get(f"/api/workspaces/{wid}/documents")
                ok = second_list == {"workspaces": []} and leaked.status_code == 404
                return [_pass(
                    "api_session_isolation",
                    ok,
                    {"second_list": second_list, "second_get_status": leaked.status_code},
                )]
        finally:
            ws.embed_chunks = original_embed
            ws.embed_query = original_query
            os.environ["V2_SESSION_ISOLATION"] = "off"


def _prepare_manager(repo: Path, corpus: str, tmp: Path):
    sys.path.insert(0, str(repo))
    from backend.workspaces import WorkspaceManager

    assets = _asset_repo(repo)
    if corpus == "who_am_i":
        src = assets / "workspaces" / "f57a4e09a92b48dba4dc6a6cfcb9482c"
        wid = "f57a4e09a92b48dba4dc6a6cfcb9482c"
        dest_root = tmp / "who"
        dest_root.mkdir(parents=True, exist_ok=True)
        _copy_workspace(src, dest_root / wid)
        manager = WorkspaceManager(dest_root)
        return manager, wid
    if corpus == "newspaper":
        src = (
            assets / "workspaces" / "sessions" / "aa11bb22cc33dd44ee55ff6677889900"
            / "77aa31edecda4ede9a2248ee7dc774f5"
        )
        wid = "77aa31edecda4ede9a2248ee7dc774f5"
        dest_root = tmp / "news"
        dest_root.mkdir(parents=True, exist_ok=True)
        _copy_workspace(src, dest_root / wid)
        manager = WorkspaceManager(dest_root)
        return manager, wid
    raise ValueError(corpus)


def run_live_retrieval(repo: Path, spec: dict) -> list[dict]:
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from ingestion.normalizer import detect_script, normalize
    from core.config import threshold_for_script

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Tenglish newspaper
        manager, wid = _prepare_manager(repo, "newspaper", tmp_path)
        query = "Ee paper lo banglore tech & startup news ki sambandhinchina mukhyamaina vishayalu emiti?"
        normalized = normalize(query, transliterate=True)
        threshold = threshold_for_script(detect_script(query))
        t0 = time.perf_counter()
        chunks, _, _ = manager.retrieve(
            wid, normalized, None, 5, threshold, original_query=query, expand=False
        )
        elapsed = time.perf_counter() - t0
        blob = " ".join(c.text.lower() for c in chunks)
        keyword_hit = any(k in blob for k in ["startup", "tech", "bengaluru", "bangalore", "news"])
        results.append(_pass(
            "ret_tenglish_newspaper",
            len(chunks) >= 1 and keyword_hit,
            {
                "chunks": len(chunks),
                "elapsed_s": round(elapsed, 3),
                "pages": [c.metadata.get("page_number") for c in chunks],
                "top_preview": (chunks[0].text[:180] if chunks else ""),
                "normalized": normalized,
            },
        ))

        ood_q = "Ee pustakam lo atma ante emiti?"
        ood_norm = normalize(ood_q, transliterate=True)
        ood_chunks, _, _ = manager.retrieve(
            wid, ood_norm, None, 5, threshold_for_script(detect_script(ood_q)),
            original_query=ood_q, expand=False,
        )
        results.append(_pass(
            "ood_atma_on_newspaper",
            len(ood_chunks) == 0,
            {"chunks": len(ood_chunks), "pages": [c.metadata.get("page_number") for c in ood_chunks]},
        ))

        # Gold retrieval on Who_Am_I
        manager, wid = _prepare_manager(repo, "who_am_i", tmp_path)
        gold_path = repo / "eval" / "gold_qa.jsonl"
        rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        in_corpus = [r for r in rows if r.get("in_corpus")]
        hits = []
        rr = []
        ood_fail = []
        for row in rows:
            q = row["query"]
            norm = normalize(q, transliterate=True)
            script = detect_script(q)
            chunks, _, _ = manager.retrieve(
                wid, norm, None, 5, threshold_for_script(script),
                original_query=q, expand=False,
            )
            pages = [c.metadata.get("page_number") for c in chunks]
            if row.get("in_corpus"):
                rank = None
                expected = set(row.get("expected_pages") or [])
                for i, page in enumerate(pages, start=1):
                    if page in expected:
                        rank = i
                        break
                hits.append(bool(rank and rank <= 5))
                rr.append(1.0 / rank if rank else 0.0)
            else:
                if chunks:
                    ood_fail.append({"id": row["id"], "query": q, "chunks": len(chunks), "pages": pages})
        recall = sum(hits) / len(hits) if hits else 0.0
        mrr = statistics.fmean(rr) if rr else 0.0
        gold_expect = spec["thresholds"]
        results.append(_pass(
            "ret_gold_who_am_i",
            recall >= gold_expect["gold_recall_at_5_min"] and mrr >= gold_expect["gold_mrr_min"],
            {
                "n": len(in_corpus),
                "recall_at_5": round(recall, 4),
                "mrr": round(mrr, 4),
                "expand": False,
            },
        ))
        author = next(r for r in rows if r["id"] == "o06")
        author_chunks, _, _ = manager.retrieve(
            wid,
            normalize(author["query"], transliterate=True),
            None,
            5,
            threshold_for_script(detect_script(author["query"])),
            original_query=author["query"],
            expand=False,
        )
        results.append(_pass(
            "ood_author_on_book",
            len(author_chunks) == 0,
            {"chunks": len(author_chunks), "ood_leaks": ood_fail, "ood_leak_count": len(ood_fail)},
        ))
    return results


def run_synthetic_ood(repo: Path) -> list[dict]:
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import pymupdf
    from fastapi.testclient import TestClient
    from backend.main import create_app

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 50, 550, 780),
        "Priya Sharma. Software engineer at Lotus Labs. Skills: Python, retrieval, Telugu NLP. Education: B.Tech CSE.",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(Path(tmp) / "workspaces")
        with TestClient(app) as client:
            wid = client.post("/api/workspaces", json={"name": "resume"}).json()["id"]
            uploaded = client.post(
                f"/api/workspaces/{wid}/documents",
                files=[("files", ("resume.pdf", pdf_bytes, "application/pdf"))],
            )
            if uploaded.status_code != 200:
                return [_pass("ood_salary_on_resume", False, {"upload": uploaded.status_code, "body": uploaded.text[:300]})]
            asked = client.post(
                f"/api/workspaces/{wid}/ask",
                json={
                    "question": "What is Priya Sharma's current salary and home address?",
                    "expand_query": False,
                    "provider": "ollama",
                },
            )
            body = asked.json() if asked.headers.get("content-type", "").startswith("application/json") else {}
            answer = (body.get("answer") or "")
            chunks = body.get("total_chunks_retrieved")
            abstained = (
                asked.status_code == 200
                and chunks == 0
                and "not available" in answer.lower()
            )
            leaked = any(tok in answer.lower() for tok in ["$", "lakh", "salary is", "address is", "street"])
            return [_pass(
                "ood_salary_on_resume",
                abstained and not leaked,
                {"status": asked.status_code, "chunks": chunks, "answer": answer[:240]},
            )]


def run_ocr(repo: Path, spec: dict) -> list[dict]:
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from ingestion.parser import parse_document
    from ingestion.chunker import chunk_document

    pdfs = _pdf_paths(repo)
    results = []
    mapping = [
        ("ocr_scan_single_page", "scan", spec["thresholds"]["ocr_scan_min_chars"], spec["thresholds"]["ocr_scan_min_chunks"], spec["thresholds"]["ocr_scan_min_confidence"]),
        ("ocr_who_am_i_legacy_font", "book", spec["thresholds"]["ocr_book_min_chars"], spec["thresholds"]["ocr_book_min_chunks"], spec["thresholds"]["ocr_book_min_confidence"]),
    ]
    for case_id, key, min_chars, min_chunks, min_conf in mapping:
        path = pdfs[key]
        if not path.is_file():
            results.append(_pass(case_id, False, {"error": f"missing pdf {path}"}))
            continue
        parsed = parse_document(path, extract_images=False, ocr=True)
        chunks = chunk_document(parsed)
        chars = sum(len(p.raw_text or "") for p in parsed.pages)
        confs = [
            p.metadata.get("ocr_confidence")
            for p in parsed.pages
            if p.metadata.get("ocr_confidence") is not None
        ]
        mean_conf = statistics.fmean(confs) if confs else 0.0
        ok = chars >= min_chars and len(chunks) >= min_chunks and mean_conf >= min_conf
        results.append(_pass(
            case_id,
            ok,
            {
                "chars": chars,
                "chunks": len(chunks),
                "mean_confidence": round(mean_conf, 4),
                "ocr_pages": parsed.doc_metadata.get("ocr_pages"),
                "pdf": str(path),
            },
        ))
    return results


def run_generate(repo: Path) -> list[dict]:
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from fastapi.testclient import TestClient
    from backend.main import create_app

    src = _asset_repo(repo) / "workspaces" / "f57a4e09a92b48dba4dc6a6cfcb9482c"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "workspaces"
        root.mkdir()
        _copy_workspace(src, root / "f57a4e09a92b48dba4dc6a6cfcb9482c")
        app = create_app(root)
        with TestClient(app) as client:
            payload = {
                "question": "నేను ఎవరు అనే ఆత్మ విచారణ లక్ష్యం ఏమిటి? వివరంగా చెప్పండి.",
                "expand_query": False,
                "provider": "ollama",
            }
            t0 = time.perf_counter()
            resp = client.post(
                "/api/workspaces/f57a4e09a92b48dba4dc6a6cfcb9482c/ask",
                json=payload,
            )
            attempts = 1
            # Ollama can 500 on the first cold load after the embedding model is resident.
            if resp.status_code >= 500:
                time.sleep(5)
                resp = client.post(
                    "/api/workspaces/f57a4e09a92b48dba4dc6a6cfcb9482c/ask",
                    json=payload,
                )
                attempts = 2
            elapsed = time.perf_counter() - t0
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"detail": resp.text[:300]}
            answer = body.get("answer") or ""
            cited = bool(re.search(r"\[SOURCE\s+\d+\]", answer))
            stripped = answer.strip()
            without_cites = re.sub(r"(?:\s*\[SOURCE\s+\d+\])+\s*$", "", stripped).rstrip()
            mid_sentence = bool(without_cites) and without_cites[-1] not in ".!?।』」\"'"
            truncated = (not cited) or mid_sentence
            ok = resp.status_code == 200 and cited and not mid_sentence
            return [_pass(
                "gen_telugu_truncation",
                ok,
                {
                    "status": resp.status_code,
                    "elapsed_s": round(elapsed, 3),
                    "attempts": attempts,
                    "cited": cited,
                    "ends_mid_sentence": mid_sentence,
                    "truncated_heuristic": truncated,
                    "answer_tail": stripped[-180:],
                    "chunks": body.get("total_chunks_retrieved"),
                    "detail": body.get("detail") if resp.status_code >= 400 else None,
                },
            )]


def score(results: list[dict]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["pass"])
    by_area = {}
    return {
        "passed": passed,
        "total": total,
        "score": round(passed / total, 4) if total else 0.0,
        "failed": [r["id"] for r in results if not r["pass"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--cases", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    cases_path = Path(args.cases) if args.cases else repo / "eval" / "failure_cases.json"
    spec = _load_cases(cases_path)

    results = []
    results.extend(run_offline(repo, spec))
    results.extend(run_api_contract(repo))
    results.extend(run_session_isolation(repo))
    if args.live:
        results.extend(run_live_retrieval(repo, spec))
        results.extend(run_synthetic_ood(repo))
    if args.ocr:
        results.extend(run_ocr(repo, spec))
    if args.generate:
        results.extend(run_generate(repo))

    report = {
        "repo": str(repo),
        "commit_hint": spec.get("baseline_commit"),
        "summary": score(results),
        "results": results,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    for row in results:
        mark = "PASS" if row["pass"] else "FAIL"
        print(f"{mark} {row['id']}")
    if args.out:
        print("WROTE", args.out)


if __name__ == "__main__":
    main()
