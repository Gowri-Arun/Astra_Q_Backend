"""Benchmark local two-retrieval versus one-retrieval RAG orchestration.

Generation is mocked. Results are not end-to-end Gemini or API latency.
"""

import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_pipeline import retrieve  # noqa: E402

QUERIES = [
    "What products does INSAT-3D provide?",
    "How is sea surface temperature retrieved from INSAT-3D?",
    "How does SAPHIR measure rainfall?",
    "What are SCATSAT level 4 data products?",
    "What chlorophyll products are available from OCM?",
]
WARMUPS = 5
RUNS = 30
OUTPUT = ROOT / "artifacts" / "metrics" / "retrieval_reuse_benchmark.json"


class FakeModel:
    def generate_content(self, prompt):
        return type("Response", (), {"text": "benchmark answer"})()


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(samples):
    ordered = sorted(samples)
    return {
        "runs": len(samples),
        "mean_ms": round(statistics.mean(samples), 3),
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(ordered[int(len(ordered) * 0.95) - 1], 3),
    }


def _time(operation):
    samples = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        operation()
        samples.append((time.perf_counter_ns() - start) / 1_000_000)
    return samples


def _legacy_two_retrieval(query: str):
    retrieval_query = f"User's current question: {retrieve._expand_query(query)}"
    retrieve._get_retriever().invoke(retrieval_query)
    retrieve.rag_qa(retrieval_query, model_name="benchmark", use_fallback=False)


def main():
    load_start = time.perf_counter_ns()
    vectorstore = retrieve._get_vectorstore()
    retrieve._get_retriever()
    initialization_ms = (time.perf_counter_ns() - load_start) / 1_000_000

    original_create_model = retrieve._create_model
    original_models = retrieve._get_gemini_models
    try:
        retrieve._create_model = lambda *args, **kwargs: FakeModel()
        retrieve._get_gemini_models = lambda: ["benchmark"]
        results = {}
        for query in QUERIES:
            for _ in range(WARMUPS):
                _legacy_two_retrieval(query)
                retrieve.run_rag_pipeline(query, use_fallback=False)
            baseline_samples = _time(lambda: _legacy_two_retrieval(query))
            optimized_samples = _time(lambda: retrieve.run_rag_pipeline(query, use_fallback=False))
            results[query] = {
                "legacy_two_retrieval": {"summary": _summary(baseline_samples), "samples_ms": baseline_samples},
                "optimized_one_retrieval": {"summary": _summary(optimized_samples), "samples_ms": optimized_samples},
            }
    finally:
        retrieve._create_model = original_create_model
        retrieve._get_gemini_models = original_models

    index_dir = ROOT / "rag_pipeline" / "faiss_store"
    report = {
        "label": "mocked-generation orchestration latency; excludes Gemini/API latency",
        "environment": {"python": sys.version, "platform": platform.platform()},
        "workload": {"queries": QUERIES, "warmups_per_query": WARMUPS, "runs_per_query": RUNS},
        "index": {
            "vectors": vectorstore.index.ntotal,
            "dimensions": vectorstore.index.d,
            "index_faiss_sha256": _checksum(index_dir / "index.faiss"),
            "index_pkl_sha256": _checksum(index_dir / "index.pkl"),
            "initialization_ms": round(initialization_ms, 3),
        },
        "results": results,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
