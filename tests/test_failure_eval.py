"""Offline checks for the recurring failure-mode eval harness."""
from __future__ import annotations

import json
from pathlib import Path

from eval.run_failure_eval import run_api_contract, run_offline, run_session_isolation

REPO = Path(__file__).resolve().parent.parent
SPEC = json.loads((REPO / "eval" / "failure_cases.json").read_text(encoding="utf-8"))


def test_failure_cases_cover_required_modes():
    ids = {case["id"] for case in SPEC["cases"]}
    required = {
        "ret_tenglish_newspaper",
        "gen_telugu_truncation",
        "ood_atma_on_newspaper",
        "ood_salary_on_resume",
        "ask_frontend_html_502",
        "ask_llm_timeout_budget",
        "api_health_route",
        "api_groq_extra_field_422",
        "api_session_isolation",
        "ocr_scan_single_page",
        "ocr_who_am_i_legacy_font",
    }
    assert required <= ids
    assert SPEC["instructions"]


def test_offline_contract_cases_run():
    rows = run_offline(REPO, SPEC)
    assert {row["id"] for row in rows} >= {
        "ret_tenglish_transliteration_mangles",
        "ask_frontend_html_502",
        "api_health_route",
        "ocr_tesseract_single_pass",
    }


def test_api_contract_and_session_isolation():
    rows = run_api_contract(REPO) + run_session_isolation(REPO)
    by_id = {row["id"]: row for row in rows}
    assert by_id["api_health_route_live"]["pass"]
    assert by_id["api_groq_extra_field_422"]["pass"]
    assert by_id["api_session_isolation"]["pass"]
