#!/usr/bin/env python3
"""
evaluation/evaluate_strategies.py
Compare retrieval strategies on the development set.

Strategies:
1. FAISS dense (raw query)
2. FAISS dense (normalized query)
3. BM25 lexical
4. FAISS + BM25 fusion (raw query)
5. FAISS + BM25 fusion (normalized query)
6. FAISS + BM25 fusion (entity-focused query)
"""
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import any_source_matches, normalize_source_full
from rag_pipeline.query_normalization import normalize_query, normalize_for_bm25, normalize_for_dense
from rag_pipeline.bm25_retriever import get_bm25_retriever, bm25_search
from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion
from rag_pipeline.retrieve import _get_vectorstore, _expand_query

EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
SPLIT_PATH = EVAL_DIR / "config" / "benchmark_split.json"


def load_dev_questions():
    """Load development set questions."""
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["dev_questions"]


def get_failed_query_ids():
    """Get IDs of queries that failed in the original audit."""
    return {
        "q009", "q010", "q013", "q016", "q017", "q019", "q021", "q022",
        "q023", "q036", "q048", "q049", "q051", "q054", "q055", "q057", "q059"
    }


def classify_failure_cause(q_id):
    """Classify the root cause of retrieval failure."""
    causes = {
        "embedding_weakness": {"q009", "q016", "q017", "q019", "q023", "q049", "q054", "q055", "q057", "q059"},
        "query_too_broad": {"q010", "q013", "q022", "q036", "q051"},
        "chunking_failure": {"q021", "q048"},
    }
    for cause, ids in causes.items():
        if q_id in ids:
            return cause
    return "other"


def dense_search(query, k=10):
    """FAISS dense retrieval."""
    vectorstore = _get_vectorstore()
    results = vectorstore.similarity_search_with_score(_expand_query(query), k=k)
    return [
        {
            "id": doc.metadata.get("source", "") + ":" + str(hash(doc.page_content) % 10000),
            "source": doc.metadata.get("source", ""),
            "text": doc.page_content,
            "score": float(1.0 / (1.0 + float(score))),
        }
        for doc, score in results
    ]


def bm25_retrieve(query, k=10):
    """BM25 lexical retrieval."""
    return bm25_search(query, k=k)


def evaluate_strategy(strategy_fn, questions, k=10):
    """Evaluate a retrieval strategy on a set of questions."""
    recall_at = {1: 0, 3: 0, 5: 0, 10: 0}
    mrr_sum = 0.0
    failures = 0
    latencies = []

    for q in questions:
        q_text = q["question"]
        expected = q.get("expected_sources", [])
        if not expected:
            continue

        start = time.perf_counter()
        try:
            results = strategy_fn(q_text, k=k)
        except Exception as e:
            print(f"  Error on {q['id']}: {e}")
            results = []
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

        retrieved_sources = [r.get("source", "") for r in results]
        relevant_ranks = []
        for rank, src in enumerate(retrieved_sources):
            if any_source_matches(expected, src):
                relevant_ranks.append(rank + 1)

        if relevant_ranks:
            first_rel = min(relevant_ranks)
            for k_val in recall_at:
                if first_rel <= k_val:
                    recall_at[k_val] += 1
            mrr_sum += 1.0 / first_rel
        else:
            failures += 1

    n = len(questions)
    return {
        "recall@1": recall_at[1] / n if n else 0,
        "recall@3": recall_at[3] / n if n else 0,
        "recall@5": recall_at[5] / n if n else 0,
        "recall@10": recall_at[10] / n if n else 0,
        "mrr": mrr_sum / n if n else 0,
        "median_latency_ms": statistics.median(latencies) if latencies else 0,
        "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) > 1 else 0,
        "failures": failures,
        "n_questions": n,
    }


def evaluate_by_failure_cause(strategy_fn, questions, k=10):
    """Evaluate strategy performance by failure cause group."""
    causes = defaultdict(list)
    for q in questions:
        cause = classify_failure_cause(q["id"])
        causes[cause].append(q)

    results = {}
    for cause, cause_questions in causes.items():
        metrics = evaluate_strategy(strategy_fn, cause_questions, k=k)
        results[cause] = metrics

    return results


def main():
    print("Loading development questions...")
    dev_questions = load_dev_questions()
    print(f"Development set: {len(dev_questions)} questions")

    failed_ids = get_failed_query_ids()
    dev_failed = [q for q in dev_questions if q["id"] in failed_ids]
    print(f"Failed queries in dev set: {len(dev_failed)}")

    # Build BM25 index
    print("\nBuilding BM25 index...")
    bm25 = get_bm25_retriever()
    print(f"BM25 index: {len(bm25.chunks)} chunks")

    # Define strategies
    strategies = {
        "1_fairss_dense_raw": lambda q, k: dense_search(q, k),
        "2_fairss_dense_normalized": lambda q, k: dense_search(normalize_for_dense(q), k),
        "3_bm25_only": lambda q, k: bm25_retrieve(q, k),
        "4_fusion_raw": lambda q, k: _fusion_search(q, k, use_normalized=False),
        "5_fusion_normalized": lambda q, k: _fusion_search(q, k, use_normalized=True),
        "6_fusion_entity": lambda q, k: _entity_fusion_search(q, k),
    }

    all_results = {}

    for name, fn in strategies.items():
        print(f"\nEvaluating: {name}")
        metrics = evaluate_strategy(fn, dev_questions)
        all_results[name] = metrics
        print(f"  R@5: {metrics['recall@5']:.1%}, R@10: {metrics['recall@10']:.1%}, "
              f"MRR: {metrics['mrr']:.4f}, Failures: {metrics['failures']}, "
              f"Median: {metrics['median_latency_ms']:.1f}ms")

    # Evaluate by failure cause
    print("\n\nFailure cause breakdown:")
    for name, fn in strategies.items():
        cause_metrics = evaluate_by_failure_cause(fn, dev_questions)
        all_results[name]["by_cause"] = cause_metrics

        print(f"\n{name}:")
        for cause, metrics in cause_metrics.items():
            print(f"  {cause}: R@5={metrics['recall@5']:.1%}, Failures={metrics['failures']}")

    # Generate comparison markdown
    generate_comparison_md(all_results)

    # Save results
    results_path = RESULTS_DIR / "strategy_metrics.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")


def _fusion_search(query, k=10, use_normalized=False):
    """FAISS + BM25 fusion with RRF."""
    dense_q = normalize_for_dense(query) if use_normalized else query
    bm25_q = normalize_for_bm25(query) if use_normalized else query

    dense_results = dense_search(dense_q, k=k)
    bm25_results = bm25_retrieve(bm25_q, k=k)

    if dense_results and bm25_results:
        return reciprocal_rank_fusion([dense_results, bm25_results], k=60)[:k]
    elif dense_results:
        return dense_results[:k]
    elif bm25_results:
        return bm25_results[:k]
    return []


def _entity_fusion_search(query, k=10):
    """FAISS + BM25 fusion with entity-focused query expansion."""
    norm = normalize_query(query)

    # Build entity-focused query
    entity_terms = " ".join(norm.entities_found)
    dense_q = f"{query} {entity_terms}".strip()
    bm25_q = normalize_for_bm25(query)

    dense_results = dense_search(dense_q, k=k)
    bm25_results = bm25_retrieve(bm25_q, k=k)

    if dense_results and bm25_results:
        return reciprocal_rank_fusion([dense_results, bm25_results], k=60)[:k]
    elif dense_results:
        return dense_results[:k]
    elif bm25_results:
        return bm25_results[:k]
    return []


def generate_comparison_md(results):
    """Generate retrieval strategy comparison markdown."""
    lines = [
        "# Retrieval Strategy Comparison",
        "",
        "Development set results (24 questions)",
        "",
        "| Strategy | R@1 | R@3 | R@5 | R@10 | MRR | Median latency | p95 latency | Failures |",
        "| -------- | --: | --: | --: | ---: | --: | -------------: | ----------: | -------: |",
    ]

    for name, metrics in results.items():
        display_name = name.split("_", 1)[1] if "_" in name else name
        lines.append(
            f"| {display_name} "
            f"| {metrics['recall@1']:.1%} "
            f"| {metrics['recall@3']:.1%} "
            f"| {metrics['recall@5']:.1%} "
            f"| {metrics['recall@10']:.1%} "
            f"| {metrics['mrr']:.4f} "
            f"| {metrics['median_latency_ms']:.1f}ms "
            f"| {metrics['p95_latency_ms']:.1f}ms "
            f"| {metrics['failures']} |"
        )

    lines.extend([
        "",
        "## Results by Failure Category",
        "",
    ])

    cause_names = ["embedding_weakness", "query_too_broad", "chunking_failure", "other"]
    for cause in cause_names:
        has_data = any(
            cause in results[name].get("by_cause", {})
            for name in results
        )
        if not has_data:
            continue

        lines.extend([
            f"### {cause}",
            "",
            "| Strategy | R@5 | R@10 | MRR | Failures |",
            "| -------- | --: | ---: | --: | -------: |",
        ])

        for name, metrics in results.items():
            cause_data = metrics.get("by_cause", {}).get(cause, {})
            if cause_data:
                display_name = name.split("_", 1)[1] if "_" in name else name
                lines.append(
                    f"| {display_name} "
                    f"| {cause_data.get('recall@5', 0):.1%} "
                    f"| {cause_data.get('recall@10', 0):.1%} "
                    f"| {cause_data.get('mrr', 0):.4f} "
                    f"| {cause_data.get('failures', 0)} |"
                )

        lines.append("")

    md_path = RESULTS_DIR / "retrieval_strategy_comparison.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Comparison saved to {md_path}")


if __name__ == "__main__":
    main()
