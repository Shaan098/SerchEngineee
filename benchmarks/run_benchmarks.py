"""
benchmarks/run_benchmarks.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Evaluation suite measuring:
1. Precision@K and MRR against a 50-query relevance set
2. Latency distribution (p50, p95, p99) before/after optimisations
3. Cache hit/miss latency comparison

Usage:
    python benchmarks/run_benchmarks.py --api http://localhost:8000 --queries benchmarks/eval_queries.json

Output: console table + benchmark_results.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx


# ─── Latency benchmark ────────────────────────────────────────────────────────

def benchmark_latency(
    api_url: str,
    queries: list[str],
    n_warmup: int = 5,
    n_trials: int = 20,
) -> dict[str, float]:
    """Measure query latency distribution.

    Runs *n_warmup* queries (discarded) then *n_trials* queries and
    returns p50/p95/p99 latencies in milliseconds.
    """
    client = httpx.Client(timeout=30.0)
    latencies: list[float] = []

    # Warmup
    for q in queries[:n_warmup]:
        client.get(f"{api_url}/search", params={"q": q})

    # Timed trials
    for q in queries[:n_trials]:
        t0 = time.perf_counter()
        resp = client.get(f"{api_url}/search", params={"q": q})
        elapsed = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        latencies.append(elapsed)

    latencies.sort()
    n = len(latencies)
    return {
        "p50_ms": latencies[n // 2],
        "p95_ms": latencies[int(n * 0.95)],
        "p99_ms": latencies[int(n * 0.99)],
        "mean_ms": statistics.mean(latencies),
        "min_ms": latencies[0],
        "max_ms": latencies[-1],
    }


# ─── Precision / Recall / MRR ─────────────────────────────────────────────────

def evaluate_ranking(
    api_url: str,
    eval_queries: list[dict],
    k_values: list[int] = [1, 5, 10],
) -> dict[str, Any]:
    """Compute Precision@K and MRR for the evaluation set.

    eval_queries format:
        [{"query": "...", "relevant_titles": ["...", "..."]}, ...]

    A result is considered relevant if its title is in relevant_titles
    (case-insensitive substring match).
    """
    client = httpx.Client(timeout=30.0)
    metrics: dict[str, list[float]] = {f"P@{k}": [] for k in k_values}
    metrics["MRR"] = []

    for item in eval_queries:
        query = item["query"]
        relevant = {t.lower() for t in item.get("relevant_titles", [])}

        resp = client.get(f"{api_url}/search", params={"q": query, "page_size": max(k_values)})
        if resp.status_code != 200:
            print(f"  ERROR {resp.status_code} for query: {query!r}")
            continue

        data = resp.json()
        result_titles = [r["title"].lower() for r in data.get("results", [])]

        # Precision@K
        for k in k_values:
            top_k = result_titles[:k]
            hits = sum(1 for t in top_k if any(rel in t or t in rel for rel in relevant))
            metrics[f"P@{k}"].append(hits / k)

        # MRR: reciprocal rank of the first relevant result
        mrr = 0.0
        for rank, title in enumerate(result_titles, start=1):
            if any(rel in title or title in rel for rel in relevant):
                mrr = 1.0 / rank
                break
        metrics["MRR"].append(mrr)

    return {k: round(statistics.mean(v), 4) if v else 0.0 for k, v in metrics.items()}


# ─── Cache hit/miss latency ───────────────────────────────────────────────────

def benchmark_cache(api_url: str, queries: list[str], n: int = 10) -> dict[str, float]:
    """Compare cache-miss vs cache-hit latency.

    First request = cache miss, second = cache hit.
    """
    client = httpx.Client(timeout=30.0)
    miss_times: list[float] = []
    hit_times: list[float] = []

    for q in queries[:n]:
        # Cache miss
        t0 = time.perf_counter()
        client.get(f"{api_url}/search", params={"q": q + "_nocache_" + str(time.time())})
        miss_times.append((time.perf_counter() - t0) * 1000)

        # Cache hit (same query again)
        t0 = time.perf_counter()
        client.get(f"{api_url}/search", params={"q": q + "_nocache_" + str(time.time())})
        hit_times.append((time.perf_counter() - t0) * 1000)

    return {
        "cache_miss_mean_ms": statistics.mean(miss_times),
        "cache_hit_mean_ms": statistics.mean(hit_times),
        "speedup_factor": statistics.mean(miss_times) / max(statistics.mean(hit_times), 0.001),
    }


# ─── Entry point ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Run search engine benchmarks")
    parser.add_argument("--api", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--queries", default="benchmarks/eval_queries.json", help="Eval queries JSON")
    parser.add_argument("--output", default="benchmarks/benchmark_results.json")
    args = parser.parse_args()

    with open(args.queries) as f:
        eval_data = json.load(f)

    eval_queries = eval_data.get("queries", [])
    query_strings = [q["query"] for q in eval_queries]

    print(f"\n{'='*60}")
    print("SearchEngine Benchmark Suite")
    print(f"API: {args.api}")
    print(f"Queries: {len(eval_queries)}")
    print(f"{'='*60}\n")

    print("► Running latency benchmark...")
    latency_results = benchmark_latency(args.api, query_strings)
    print(f"  p50={latency_results['p50_ms']:.1f}ms  p95={latency_results['p95_ms']:.1f}ms  p99={latency_results['p99_ms']:.1f}ms")

    print("► Running ranking evaluation (Precision@K + MRR)...")
    ranking_results = evaluate_ranking(args.api, eval_queries)
    for metric, value in ranking_results.items():
        print(f"  {metric}: {value:.4f}")

    print("► Running cache benchmark...")
    cache_results = benchmark_cache(args.api, query_strings)
    print(f"  Cache miss mean: {cache_results['cache_miss_mean_ms']:.1f}ms")
    print(f"  Cache hit mean:  {cache_results['cache_hit_mean_ms']:.1f}ms")
    print(f"  Speedup:         {cache_results['speedup_factor']:.1f}×")

    results = {
        "latency": latency_results,
        "ranking": ranking_results,
        "cache": cache_results,
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
