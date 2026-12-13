import json
import time
from pathlib import Path

import numpy as np
from sqlalchemy import text

from database_setup import engine
from services.retrieval import HybridRetriever


def benchmark_speedup(retriever: HybridRetriever, queries: list[dict]) -> dict:
    """Measure Exact Seq Scan vs HNSW Index Scan latency on the current DB."""
    query_vecs = [str(retriever.embedder.encode(q["query"]).tolist()) for q in queries]
    sql = text("""
        SELECT id, error_code
        FROM historical_tickets
        ORDER BY embedding <=> CAST(:vec AS vector)
        LIMIT 5
    """)

    exact_ms, hnsw_ms = [], []
    exact_plan, hnsw_plan = "", ""

    with engine.connect() as conn:
        # 1. Exact Sequential Scan (disable index scan inside local transaction)
        with conn.begin():
            conn.execute(text("SET LOCAL enable_indexscan = off;"))
            conn.execute(text("SET LOCAL enable_bitmapscan = off;"))
            exact_plan = conn.execute(
                text("EXPLAIN SELECT id FROM historical_tickets ORDER BY embedding <=> CAST(:vec AS vector) LIMIT 5"),
                {"vec": query_vecs[0]},
            ).fetchall()
            for v in query_vecs:
                t0 = time.perf_counter()
                conn.execute(sql, {"vec": v}).fetchall()
                exact_ms.append((time.perf_counter() - t0) * 1000)

        # 2. HNSW Index Scan
        with conn.begin():
            conn.execute(text("SET LOCAL enable_indexscan = on;"))
            conn.execute(text("SET LOCAL hnsw.ef_search = 40;"))
            hnsw_plan = conn.execute(
                text("EXPLAIN SELECT id FROM historical_tickets ORDER BY embedding <=> CAST(:vec AS vector) LIMIT 5"),
                {"vec": query_vecs[0]},
            ).fetchall()
            for v in query_vecs:
                t0 = time.perf_counter()
                conn.execute(sql, {"vec": v}).fetchall()
                hnsw_ms.append((time.perf_counter() - t0) * 1000)

    exact_avg = float(np.mean(exact_ms))
    hnsw_avg = float(np.mean(hnsw_ms))
    speedup = round(exact_avg / hnsw_avg, 2) if hnsw_avg > 0 else 0.0

    return {
        "queries_tested": len(queries),
        "exact_scan_avg_ms": round(exact_avg, 2),
        "exact_scan_p95_ms": round(float(np.percentile(exact_ms, 95)), 2),
        "hnsw_scan_avg_ms": round(hnsw_avg, 2),
        "hnsw_scan_p95_ms": round(float(np.percentile(hnsw_ms, 95)), 2),
        "speedup_factor": speedup,
        "exact_plan_sample": [row[0] for row in exact_plan[:3]],
        "hnsw_plan_sample": [row[0] for row in hnsw_plan[:3]],
    }


def compute_metrics(ranked_codes: list[str], expected_code: str) -> tuple[int, float]:
    """Return (hit_at_5, reciprocal_rank)."""
    for rank, code in enumerate(ranked_codes[:5], start=1):
        if code == expected_code:
            return 1, 1.0 / rank
    return 0, 0.0


def benchmark_quality(retriever: HybridRetriever, queries: list[dict]) -> dict:
    """Compare Recall@5 and MRR across Vector-only, Hybrid RRF, and Hybrid+Reranker."""
    modes = {"vector_only": [], "hybrid_rrf": [], "hybrid_rrf_rerank": []}

    for item in queries:
        q = item["query"]
        expected = item["expected_error_code"]

        vec_res = retriever.vector_search(q, top_k=5)
        modes["vector_only"].append(compute_metrics([r["error_code"] for r in vec_res], expected))

        rrf_res = retriever.hybrid_rrf_search(q, candidate_k=20, top_n=5)
        modes["hybrid_rrf"].append(compute_metrics([r.error_code for r in rrf_res], expected))

        rerank_res = retriever.search_and_rerank(q, candidate_k=20, top_k=5, min_rerank_score=-10.0)
        modes["hybrid_rrf_rerank"].append(compute_metrics([r.error_code for r in rerank_res], expected))

    summary = {}
    for mode_name, results in modes.items():
        hits = [r[0] for r in results]
        rrs = [r[1] for r in results]
        summary[mode_name] = {
            "recall_at_5": round(sum(hits) / len(hits), 4),
            "mrr": round(sum(rrs) / len(rrs), 4),
        }
    return summary


def main() -> None:
    golden_path = Path("benchmarks/golden_queries.json")
    if not golden_path.exists():
        raise FileNotFoundError("Run `python ingest_data.py --count 10000 --reset` first.")

    queries = json.loads(golden_path.read_text(encoding="utf-8"))
    with engine.connect() as conn:
        row_count = conn.execute(text("SELECT COUNT(*) FROM historical_tickets")).scalar_one()

    print(f"Benchmarking against {row_count} rows (SYNTHETIC dataset) and {len(queries)} queries...")
    retriever = HybridRetriever()

    print("\n1) Running Exact Scan vs HNSW Speedup Benchmark...")
    speed = benchmark_speedup(retriever, queries)

    print("2) Running Quality Benchmark (Vector vs Hybrid RRF vs Hybrid + ms-marco-MiniLM-L-6-v2)...")
    quality = benchmark_quality(retriever, queries)

    report = {
        "dataset_type": "synthetic",
        "total_rows": row_count,
        "golden_queries": len(queries),
        "speed_benchmark": speed,
        "quality_benchmark": quality,
    }

    out_path = Path("benchmarks/retrieval_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK COMPLETE ===")
    print(json.dumps(report, indent=2))
    print(f"\nSaved proof to -> {out_path}")


if __name__ == "__main__":
    main()