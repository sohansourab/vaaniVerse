#!/usr/bin/env python3
"""
Compare legacy and v2 retrieval on the same persisted benchmark index.

Usage:
    python eval/run_v2_eval.py --mode legacy --out eval/v2_legacy.json
    python eval/run_v2_eval.py --mode off --out eval/v2_off.json
    python eval/run_v2_eval.py --mode fallback --out eval/v2_fallback.json
    python eval/run_v2_eval.py --mode llm --out eval/v2_llm.json
    python eval/run_v2_eval.py --mode llm --diagnostics --out eval/v2_diagnostics.json

The existing index is read only. Latency includes query expansion.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def diagnostic_metrics(rows: list[dict]) -> dict:
    result = {}
    in_rows = [r for r in rows if r["in_corpus"]]
    for key, label in [
        ("all", "Overall"), ("telugu", "Telugu"),
        ("roman", "Tenglish"), ("english", "English"),
    ]:
        group = [r for r in in_rows if key == "all" or r["language"] == key]
        if not group:
            continue
        metrics = {"n": len(group)}
        for k in (5, 10, 20):
            metrics[f"recall_at_{k}"] = round(
                sum(bool(r["first_hit_rank"] and r["first_hit_rank"] <= k) for r in group)
                / len(group), 4
            )
        metrics["mrr"] = round(statistics.fmean(
            1.0 / r["first_hit_rank"] if r["first_hit_rank"] else 0.0
            for r in group
        ), 4)
        metrics["mrr_at_5"] = round(statistics.fmean(
            1.0 / r["first_hit_rank"]
            if r["first_hit_rank"] and r["first_hit_rank"] <= 5 else 0.0
            for r in group
        ), 4)
        metrics["avg_latency_s"] = round(
            statistics.fmean(r["latency_ms"] for r in group) / 1000, 4
        )
        metrics["avg_retrieval_s"] = round(
            statistics.fmean(r["retrieval_ms"] for r in group) / 1000, 4
        )
        result[label] = metrics
    return result


def print_diagnostics(rows: list[dict], metrics: dict) -> None:
    print("\nGroup       n   Recall@5  Recall@10  Recall@20    MRR@20   MRR@5   Avg latency")
    for label, m in metrics.items():
        print(
            f"{label:<10} {m['n']:>2}   {m['recall_at_5']:>7.2%}   "
            f"{m['recall_at_10']:>8.2%}   {m['recall_at_20']:>8.2%}   "
            f"{m['mrr']:.4f}  {m['mrr_at_5']:.4f}   {m['avg_latency_s']:.3f}s"
        )
    misses = [
        r for r in rows
        if r["in_corpus"] and not (r["first_hit_rank"] and r["first_hit_rank"] <= 5)
    ]
    print(f"\nMissed top-5: {len(misses)}")
    for r in misses:
        rank = r["first_hit_rank"]
        location = f"top-20, rank {rank}" if rank else "missed top-20"
        notes = ", ".join(r.get("diagnosis", []))
        print(
            f"  {r['id']} [{r['language']}] {r['query']} | expected pages "
            f"{r['expected_pages']} | {location} | top-5 pages "
            f"{r['retrieved_pages'][:5]} | {notes}"
        )


def diagnose(item: dict, rank: int | None, catalog: list[dict]) -> list[str]:
    expected = set(item["expected_pages"])
    targets = [r for r in catalog if r.get("page_number") in expected]
    notes = []
    if not targets:
        notes.append("expected pages absent from index")
    if rank and rank <= 20:
        notes.append("ranking")
    elif targets:
        notes.append("candidate retrieval")
    if targets:
        texts = [r.get("text", "") for r in targets]
        endings = (".", "?", "!", "।", "॥", '"', "”", "'")
        if any(not t.rstrip().endswith(endings) for t in texts) or len(targets) > len(
            {r.get("page_number") for r in targets}
        ):
            notes.append("possible chunk/page split")
        if any(
            r.get("ocr_engine")
            and isinstance(r.get("ocr_confidence"), (int, float))
                and r["ocr_confidence"] < 0.85
                for r in targets
        ):
            notes.append("low-confidence OCR")
    if item["language"] in {"roman", "english"}:
        notes.append("cross-script query")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["legacy", "off", "fallback", "llm"], default="fallback")
    parser.add_argument("--gold", type=Path, default=REPO / "eval" / "gold_qa.jsonl")
    parser.add_argument("--out", type=Path, default=REPO / "eval" / "v2_results.json")
    parser.add_argument("--gated", action="store_true", help="Apply the API's per-script relevance thresholds.")
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="Retrieve 20 results, report per-language metrics and missed in-corpus queries.",
    )
    parser.add_argument(
        "--expansion-cache", type=Path,
        help="Save/reuse query expansions across diagnostic runs for a controlled comparison.",
    )
    parser.add_argument(
        "--index-dir", type=Path,
        help="Evaluate a separate persisted index (index.faiss, chunks.json, bm25.json).",
    )
    args = parser.parse_args()

    from backend.workspaces import WorkspaceIndex
    from core.config import FAISS_INDEX_PATH, threshold_for_script
    from eval.run_eval import OfflineSearcher, aggregate, load_gold
    from ingestion.normalizer import detect_script, normalize
    from retrieval import query_expansion

    gold = load_gold(args.gold)
    if args.index_dir:
        if args.mode == "legacy":
            parser.error("--index-dir requires a v2 mode.")
        store = WorkspaceIndex(args.index_dir)
        store.load_from(args.index_dir)
    else:
        legacy = OfflineSearcher()
        if args.mode == "legacy":
            store = legacy._store
        else:
            store = WorkspaceIndex(Path(FAISS_INDEX_PATH).parent)
            store._store = legacy._store._store

    query_expansion.clear_cache()
    cache: dict = {}
    if args.expansion_cache and args.expansion_cache.exists():
        cache = json.loads(args.expansion_cache.read_text(encoding="utf-8"))

    if args.diagnostics:
        gold = [item for item in gold if item["in_corpus"]]
        from retrieval.embeddings import embed_query
        embed_query("warmup")
        from retrieval import v2_reranker
        if v2_reranker.enabled():
            v2_reranker.get_model()

    catalog = store.catalog() if args.diagnostics else []
    rows = []
    methods: dict[str, int] = {}
    for item in gold:
        started = time.perf_counter()
        normalized = normalize(item["query"], transliterate=True)
        threshold = threshold_for_script(detect_script(item["query"])) if args.gated else 0.0
        replay_ms = None
        if args.mode == "legacy":
            retrieval_started = time.perf_counter()
            chunks = store.query(normalized, top_k=20 if args.diagnostics else 5, score_threshold=threshold)
        else:
            from retrieval.v2_retrieval import fusion_mode
            cache_key = json.dumps(
                [item["id"], item["query"], args.mode, fusion_mode() == "rrf"],
                ensure_ascii=False,
            )
            # Reuse the baseline expansion when it already contains every variant.
            base_key = json.dumps(
                [item["id"], item["query"], args.mode, False], ensure_ascii=False
            )
            cached = None
            if args.expansion_cache:
                if cache_key in cache:
                    cached = cache[cache_key]
                elif base_key in cache:
                    cached = dict(cache[base_key])
                    exp = query_expansion.Expansion(list(cached["queries"]), cached["method"])
                    if fusion_mode() == "rrf":
                        exp = query_expansion._complete_tenglish(normalized, item["query"].strip(), exp)
                    cached["queries"] = exp.queries

            if cached is not None:
                expansion = query_expansion.Expansion(list(cached["queries"]), cached["method"])
                replay_ms = float(cached["expansion_ms"])
            else:
                expansion_started = time.perf_counter()
                expansion = query_expansion.expand_query(
                    normalized, original_query=item["query"], mode=args.mode
                )
                if args.expansion_cache:
                    cache[cache_key] = {
                        "queries": expansion.queries,
                        "method": expansion.method,
                        "expansion_ms": (time.perf_counter() - expansion_started) * 1000,
                    }
                    args.expansion_cache.parent.mkdir(parents=True, exist_ok=True)
                    args.expansion_cache.write_text(
                        json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
            methods[expansion.method] = methods.get(expansion.method, 0) + 1
            retrieval_started = time.perf_counter()
            chunks = store.query(
                normalized,
                top_k=20 if args.diagnostics else 5,
                score_threshold=threshold,
                expanded_queries=expansion.queries,
            )
        finished = time.perf_counter()
        elapsed = (finished - started) * 1000
        if replay_ms is not None:
            elapsed = replay_ms + (finished - started) * 1000
        pages = [c.metadata.get("page_number", "?") for c in chunks]
        expected = set(item["expected_pages"])
        hits = [p for p in pages if p in expected]
        row = {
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
        }
        if args.diagnostics:
            row.update({
                "query": item["query"],
                "retrieved_chunk_ids": [c.chunk_id for c in chunks],
                "retrieval_ms": round((finished - retrieval_started) * 1000, 2),
                "expanded_queries": [] if args.mode == "legacy" else expansion.queries,
                "reranked": any("v2_rerank_score" in c.metadata for c in chunks),
            })
            if not (row["first_hit_rank"] and row["first_hit_rank"] <= 5):
                row["diagnosis"] = diagnose(item, row["first_hit_rank"], catalog)
        rows.append(row)
        print(f"  {item['id']:>4} pages={pages} hit={bool(hits)} {elapsed:.0f}ms", flush=True)

    summary = aggregate(rows, [], store.total_vectors, 20 if args.diagnostics else 5, 0.45, True)
    summary["mode"] = args.mode
    summary["gated"] = args.gated
    summary["expansion_methods"] = methods
    if args.diagnostics:
        summary["diagnostics"] = diagnostic_metrics(rows)
        summary["configuration"] = {
            name: os.getenv(name)
            for name in (
                "V2_FUSION_MODE", "V2_RRF_CANDIDATES", "V2_RERANKER",
                "V2_RERANKER_CANDIDATES", "V2_RERANKER_MODEL",
            )
        }
        summary["expansion_replayed"] = bool(args.expansion_cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.diagnostics:
        print_diagnostics(rows, summary["diagnostics"])
    else:
        print(json.dumps({
            "mode": args.mode,
            "expansion_methods": methods,
            "retrieval": summary["retrieval"],
        }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
