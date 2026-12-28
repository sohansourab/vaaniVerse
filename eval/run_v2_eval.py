#!/usr/bin/env python3
"""
Compare legacy and v2 retrieval on the same persisted benchmark index.

Usage:
    python eval/run_v2_eval.py --mode legacy --out eval/v2_legacy.json
    python eval/run_v2_eval.py --mode off --out eval/v2_off.json
    python eval/run_v2_eval.py --mode fallback --out eval/v2_fallback.json
    python eval/run_v2_eval.py --mode llm --out eval/v2_llm.json

The existing index is read only. Latency includes query expansion.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["legacy", "off", "fallback", "llm"], default="fallback")
    parser.add_argument("--gold", type=Path, default=REPO / "eval" / "gold_qa.jsonl")
    parser.add_argument("--out", type=Path, default=REPO / "eval" / "v2_results.json")
    parser.add_argument("--gated", action="store_true", help="Apply the API's per-script relevance thresholds.")
    args = parser.parse_args()

    from backend.workspaces import WorkspaceIndex
    from core.config import FAISS_INDEX_PATH, threshold_for_script
    from eval.run_eval import OfflineSearcher, aggregate, load_gold
    from ingestion.normalizer import detect_script, normalize
    from retrieval import query_expansion

    legacy = OfflineSearcher()
    gold = load_gold(args.gold)

    if args.mode == "legacy":
        store = legacy._store
    else:
        store = WorkspaceIndex(Path(FAISS_INDEX_PATH).parent)
        store._store = legacy._store._store

    query_expansion.clear_cache()
    rows = []
    methods: dict[str, int] = {}
    for item in gold:
        started = time.perf_counter()
        normalized = normalize(item["query"], transliterate=True)
        threshold = threshold_for_script(detect_script(item["query"])) if args.gated else 0.0
        if args.mode == "legacy":
            chunks = store.query(normalized, top_k=5, score_threshold=threshold)
        else:
            expansion = query_expansion.expand_query(
                normalized, original_query=item["query"], mode=args.mode
            )
            methods[expansion.method] = methods.get(expansion.method, 0) + 1
            chunks = store.query(
                normalized,
                top_k=5,
                score_threshold=threshold,
                expanded_queries=expansion.queries,
            )
        elapsed = (time.perf_counter() - started) * 1000
        pages = [c.metadata.get("page_number", "?") for c in chunks]
        expected = set(item["expected_pages"])
        hits = [p for p in pages if p in expected]
        rows.append({
            "id": item["id"],
            "language": item["language"],
            "in_corpus": item["in_corpus"],
            "expected_pages": sorted(expected),
            "retrieved_pages": pages,
            "hit": bool(hits),
            "first_hit_rank": next((i + 1 for i, p in enumerate(pages) if p in expected), None),
            "precision": len(hits) / len(pages) if pages else 0.0,
            "passed_threshold": len(chunks),
            "latency_ms": round(elapsed, 2),
            "top_scores": [round(c.score, 4) for c in chunks[:3]],
        })
        print(f"  {item['id']:>4} pages={pages} hit={bool(hits)} {elapsed:.0f}ms", flush=True)

    summary = aggregate(rows, [], store.total_vectors, 5, 0.45, True)
    summary["mode"] = args.mode
    summary["gated"] = args.gated
    summary["expansion_methods"] = methods
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "mode": args.mode,
        "expansion_methods": methods,
        "retrieval": summary["retrieval"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
