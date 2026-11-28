"""Compare dense, BM25, and hybrid RRF on the frozen retrieval split."""

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import any_source_matches  # noqa: E402
from evaluation.core.splits import load_split, validate_split  # noqa: E402
from evaluation.validation import audit_benchmark_integrity as audit  # noqa: E402
from rag_pipeline.bm25_retriever import bm25_search, get_bm25_retriever  # noqa: E402
from rag_pipeline.hybrid_retriever import HybridRetriever, _dense_chunk_id  # noqa: E402
from rag_pipeline.retrieve import _expand_query, _get_vectorstore  # noqa: E402

K = 5
WARMUPS = 2
HYBRID_CONFIGS = {
    "equal": (0.5, 0.5),
    "dense_weighted": (0.75, 0.25),
    "bm25_weighted": (0.25, 0.75),
}
OUTPUT = ROOT / "artifacts" / "metrics" / "dense_bm25_hybrid_comparison.json"


def _checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dense(query, k=K):
    vectorstore = _get_vectorstore()
    return [
        {"id": _dense_chunk_id(vectorstore, doc), "source": doc.metadata.get("source", ""), "text": doc.page_content}
        for doc, _ in vectorstore.similarity_search_with_score(_expand_query(query), k=k)
    ]


def _metrics(results):
    latencies = [item["latency_ms"] for item in results]
    first_ranks = [item["first_relevant_rank"] for item in results]
    ordered = sorted(latencies)
    n = len(results)
    return {
        "n_queries": n,
        "failed_queries": sum(rank is None for rank in first_ranks),
        "source_hit@1": round(sum(rank is not None and rank <= 1 for rank in first_ranks) / n, 4),
        "source_hit@3": round(sum(rank is not None and rank <= 3 for rank in first_ranks) / n, 4),
        "source_hit@5": round(sum(rank is not None and rank <= 5 for rank in first_ranks) / n, 4),
        "mrr": round(sum(1 / rank if rank else 0 for rank in first_ranks) / n, 4),
        "mean_latency_ms": round(statistics.mean(latencies), 3),
        "median_latency_ms": round(statistics.median(latencies), 3),
        "p95_latency_ms": round(ordered[int(len(ordered) * 0.95) - 1], 3),
    }


def _evaluate(name, search, questions):
    for question in questions[:WARMUPS]:
        search(question["question"])
    records = []
    for question in questions:
        start = time.perf_counter_ns()
        results = search(question["question"])
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        sources = [result["source"] for result in results]
        first_rank = next((rank for rank, source in enumerate(sources, 1) if any_source_matches(question["expected_sources"], source)), None)
        records.append({
            "id": question["id"], "question": question["question"], "expected_sources": question["expected_sources"],
            "retrieved_sources": sources, "first_relevant_rank": first_rank, "latency_ms": elapsed,
        })
    return {"strategy": name, "metrics": _metrics(records), "per_query": records}


def _leakage_audit():
    audit.ROOT = ROOT
    audit.EVAL_DIR = ROOT / "evaluation"
    audit.PRODUCTION_FILES = [ROOT / "rag_pipeline" / name for name in ("query_normalization.py", "bm25_retriever.py", "hybrid_retriever.py")]
    questions = audit.load_dataset_questions()
    findings = [finding for path in audit.PRODUCTION_FILES for finding in audit.audit_file(path, questions)]
    critical = [finding for finding in findings if finding["severity"] == "critical"]
    return {"questions": len(questions), "findings": findings, "critical_count": len(critical), "passed": not critical}


def main():
    split = load_split()
    split_errors = validate_split(split)
    start = time.perf_counter_ns()
    vectorstore = _get_vectorstore()
    vectorstore_init_ms = (time.perf_counter_ns() - start) / 1_000_000
    start = time.perf_counter_ns()
    bm25 = get_bm25_retriever()
    bm25_init_ms = (time.perf_counter_ns() - start) / 1_000_000

    dense = lambda query: _dense(query)
    lexical = lambda query: bm25_search(query, k=K)
    development = {"dense": _evaluate("dense", dense, split.dev_questions), "bm25": _evaluate("bm25", lexical, split.dev_questions)}
    for name, (dense_weight, bm25_weight) in HYBRID_CONFIGS.items():
        hybrid = HybridRetriever(dense_weight=dense_weight, bm25_weight=bm25_weight)
        development[f"hybrid_{name}"] = _evaluate(f"hybrid_{name}", hybrid.search, split.dev_questions)

    selected_name = max(
        (name for name in development if name.startswith("hybrid_")),
        key=lambda name: (development[name]["metrics"]["source_hit@5"], development[name]["metrics"]["mrr"]),
    )
    selected_weights = HYBRID_CONFIGS[selected_name.removeprefix("hybrid_")]
    held_out = {
        "dense": _evaluate("dense", dense, split.test_questions),
        "bm25": _evaluate("bm25", lexical, split.test_questions),
        selected_name: _evaluate(selected_name, HybridRetriever(dense_weight=selected_weights[0], bm25_weight=selected_weights[1]).search, split.test_questions),
    }

    report = {
        "protocol": {"metric": "source-level Hit@K (any expected source in top K), not multi-label Recall@K", "k": K, "warmups_per_strategy": WARMUPS, "selection": "highest dev source_hit@5, then dev MRR"},
        "split": {"seed": split.seed, "total_eligible": split.total_eligible, "dev_count": split.dev_count, "test_count": split.test_count, "validation_errors": split_errors},
        "leakage_audit": _leakage_audit(),
        "initialization_ms": {"faiss": round(vectorstore_init_ms, 3), "bm25": round(bm25_init_ms, 3)},
        "index": {"vectors": vectorstore.index.ntotal, "dimensions": vectorstore.index.d, "index_faiss_sha256": _checksum(ROOT / "rag_pipeline" / "faiss_store" / "index.faiss"), "index_pkl_sha256": _checksum(ROOT / "rag_pipeline" / "faiss_store" / "index.pkl"), "bm25_chunks": len(bm25.chunks)},
        "development": development,
        "selected_hybrid": {"name": selected_name, "dense_weight": selected_weights[0], "bm25_weight": selected_weights[1], "frozen_before_held_out": True},
        "held_out": held_out,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_hybrid": report["selected_hybrid"], "held_out": {name: value["metrics"] for name, value in held_out.items()}}, indent=2))


if __name__ == "__main__":
    main()
