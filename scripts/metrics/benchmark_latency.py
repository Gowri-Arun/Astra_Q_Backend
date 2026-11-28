#!/usr/bin/env python3
"""
scripts/metrics/benchmark_latency.py
Benchmark internal functions for latency measurement.
Runs in offline mode (no external services required).
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "metrics"
sys.path.insert(0, str(ROOT))


def time_function(func, *args, iterations=100, warmup=10, **kwargs):
    """Time a function with warmup runs."""
    for _ in range(warmup):
        try:
            func(*args, **kwargs)
        except Exception:
            pass

    times = []
    failures = 0
    for _ in range(iterations):
        start = time.perf_counter()
        try:
            func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        except Exception:
            failures += 1
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

    if not times:
        return {
            "mean_ms": None, "median_ms": None, "p50_ms": None,
            "p90_ms": None, "p95_ms": None, "p99_ms": None,
            "min_ms": None, "max_ms": None, "failure_rate": 1.0,
            "iterations": iterations,
        }

    sorted_times = sorted(times)
    n = len(sorted_times)

    return {
        "mean_ms": round(statistics.mean(times), 3),
        "median_ms": round(statistics.median(times), 3),
        "p50_ms": round(sorted_times[int(n * 0.50)], 3),
        "p90_ms": round(sorted_times[int(n * 0.90)], 3),
        "p95_ms": round(sorted_times[int(n * 0.95)], 3),
        "p99_ms": round(sorted_times[int(n * 0.99)], 3),
        "min_ms": round(sorted_times[0], 3),
        "max_ms": round(sorted_times[-1], 3),
        "failure_rate": round(failures / iterations, 4),
        "iterations": iterations,
    }


def bench_greeting():
    from backend.api.router_logic import handle_greeting
    handle_greeting("hello")


def bench_memory_write():
    from backend.api.router_logic import handle_memory_write
    handle_memory_write("remember that my name is test")


def bench_memory_recall():
    from backend.api.router_logic import handle_memory_recall
    handle_memory_recall("what is my name", [{"role": "user", "content": "remember that my name is test"}])


def bench_glossary():
    from backend.api.glossary import lookup_glossary
    lookup_glossary("what is insat")


def bench_decide_mode_greeting():
    from backend.api.router_logic import decide_mode
    decide_mode("hello")


def bench_decide_mode_rag():
    from backend.api.router_logic import decide_mode
    decide_mode("explain how SST is measured")


def bench_decide_mode_kg():
    from backend.api.router_logic import decide_mode
    decide_mode("which products does INSAT-3D provide")


def bench_needs_gemini_true():
    from backend.api.router_logic import needs_gemini
    needs_gemini("explain how SST is measured")


def bench_needs_gemini_false():
    from backend.api.router_logic import needs_gemini
    needs_gemini("hello")


def bench_entity_extraction():
    from backend.domain_terms import extract_satellite, mentions_entity
    extract_satellite("what products does INSAT-3D provide")
    mentions_entity("explain SST from Oceansat")


def bench_query_expansion():
    from rag_pipeline.retrieve import _expand_query
    _expand_query("what is SST")


def bench_fallback_keyword():
    from rag_pipeline.retrieve import extract_fallback_keyword
    extract_fallback_keyword("explain INSAT-3D SST data")


def bench_answer_cache_set_get():
    from backend.answer_cache import set_cached_answer, get_cached_answer
    set_cached_answer("test query", "rag", {"answer": "test"})
    get_cached_answer("test query", "rag")


def bench_rate_limiter():
    from backend.rate_limit import InMemoryRateLimiter
    limiter = InMemoryRateLimiter()
    limiter.is_allowed("bench_key")


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    benchmarks = {}

    print("Benchmarking offline functions...")

    tests = [
        ("greeting_handler", bench_greeting, 200),
        ("memory_write", bench_memory_write, 200),
        ("memory_recall", bench_memory_recall, 200),
        ("glossary_lookup", bench_glossary, 200),
        ("decide_mode_greeting", bench_decide_mode_greeting, 200),
        ("decide_mode_rag", bench_decide_mode_rag, 200),
        ("decide_mode_kg", bench_decide_mode_kg, 200),
        ("needs_gemini_true", bench_needs_gemini_true, 200),
        ("needs_gemini_false", bench_needs_gemini_false, 200),
        ("entity_extraction", bench_entity_extraction, 200),
        ("query_expansion", bench_query_expansion, 200),
        ("fallback_keyword_extraction", bench_fallback_keyword, 200),
        ("answer_cache_set_get", bench_answer_cache_set_get, 200),
        ("rate_limiter", bench_rate_limiter, 200),
    ]

    for name, func, iters in tests:
        try:
            result = time_function(func, iterations=iters)
            benchmarks[name] = result
            print(f"  {name}: median={result['median_ms']}ms, p99={result['p99_ms']}ms")
        except Exception as e:
            benchmarks[name] = {"error": str(e)}
            print(f"  {name}: ERROR - {e}")

    summary = {
        "mode": "offline",
        "description": "Latency benchmarks for local deterministic functions (no external services)",
        "benchmarks": benchmarks,
    }

    output_path = ARTIFACTS / "latency_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nLatency results written to {output_path}")


if __name__ == "__main__":
    main()
