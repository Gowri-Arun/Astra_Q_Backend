"""
evaluation/core/metrics.py
Centralized metric calculations for retrieval evaluation.

Single canonical implementation for all Recall@K, MRR, latency, and failure metrics.
"""
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class QueryResult:
    """Result of evaluating a single query."""
    query_id: str
    question: str
    expected_sources: List[str]
    retrieved_sources: List[str]
    relevant_ranks: List[int] = field(default_factory=list)
    hit_at_1: bool = False
    hit_at_3: bool = False
    hit_at_5: bool = False
    hit_at_10: bool = False
    first_relevant_rank: Optional[int] = None
    mrr_contribution: float = 0.0
    latency_ms: float = 0.0
    failed: bool = True


@dataclass
class AggregateMetrics:
    """Aggregated retrieval metrics across a set of queries."""
    n_queries: int = 0
    n_failed: int = 0
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    mean_reciprocal_source_rank: float = 0.0
    median_first_relevant_rank: float = 0.0
    median_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    failure_count: int = 0
    failure_rate: float = 0.0

    def to_dict(self) -> dict:
        return {
            "n_queries": self.n_queries,
            "n_failed": self.n_failed,
            "recall@1": round(self.recall_at_1, 4),
            "recall@3": round(self.recall_at_3, 4),
            "recall@5": round(self.recall_at_5, 4),
            "recall@10": round(self.recall_at_10, 4),
            "mrr": round(self.mrr, 4),
            "mean_reciprocal_source_rank": round(self.mean_reciprocal_source_rank, 4),
            "median_first_relevant_rank": round(self.median_first_relevant_rank, 2),
            "median_latency_ms": round(self.median_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "failure_count": self.failure_count,
            "failure_rate": round(self.failure_rate, 4),
        }


def compute_recall_at_k(query_results: List[QueryResult], k: int) -> float:
    """Compute Recall@K: fraction of queries with at least one relevant result in top-K."""
    if not query_results:
        return 0.0
    hits = sum(1 for qr in query_results if qr.first_relevant_rank is not None and qr.first_relevant_rank <= k)
    return hits / len(query_results)


def compute_mrr(query_results: List[QueryResult]) -> float:
    """Compute Mean Reciprocal Rank: average of 1/rank for first relevant result."""
    if not query_results:
        return 0.0
    total = sum(qr.mrr_contribution for qr in query_results)
    return total / len(query_results)


def compute_aggregate_metrics(
    query_results: List[QueryResult],
    latencies: Optional[List[float]] = None,
) -> AggregateMetrics:
    """Compute all aggregate metrics from a list of query results."""
    n = len(query_results)
    if n == 0:
        return AggregateMetrics()

    m = AggregateMetrics()
    m.n_queries = n
    m.n_failed = sum(1 for qr in query_results if qr.failed)
    m.failure_count = m.n_failed
    m.failure_rate = m.n_failed / n

    m.recall_at_1 = compute_recall_at_k(query_results, 1)
    m.recall_at_3 = compute_recall_at_k(query_results, 3)
    m.recall_at_5 = compute_recall_at_k(query_results, 5)
    m.recall_at_10 = compute_recall_at_k(query_results, 10)
    m.mrr = compute_mrr(query_results)

    # Median first-relevant rank (for queries that have a hit)
    hit_ranks = [qr.first_relevant_rank for qr in query_results if qr.first_relevant_rank is not None]
    m.median_first_relevant_rank = statistics.median(hit_ranks) if hit_ranks else 0.0

    # Latency metrics
    if latencies:
        m.median_latency_ms = statistics.median(latencies)
        sorted_lat = sorted(latencies)
        p95_idx = int(len(sorted_lat) * 0.95)
        m.p95_latency_ms = sorted_lat[min(p95_idx, len(sorted_lat) - 1)]

    return m


def evaluate_query(
    query_id: str,
    question: str,
    expected_sources: List[str],
    retrieved_sources: List[str],
    latency_ms: float = 0.0,
    source_match_fn=None,
) -> QueryResult:
    """
    Evaluate a single query against expected sources.

    Args:
        query_id: Unique query identifier
        question: The query text
        expected_sources: List of expected source filenames
        retrieved_sources: List of retrieved source filenames in rank order
        latency_ms: Query latency in milliseconds
        source_match_fn: Function(expected, retrieved) -> bool. If None, uses substring match.
    """
    if source_match_fn is None:
        def source_match_fn(exp, ret):
            exp_lower = exp.lower()
            ret_lower = ret.lower()
            return exp_lower in ret_lower or ret_lower in exp_lower

    relevant_ranks = []
    for rank, ret_src in enumerate(retrieved_sources):
        for exp_src in expected_sources:
            if source_match_fn(exp_src, ret_src):
                relevant_ranks.append(rank + 1)
                break

    first_rel = min(relevant_ranks) if relevant_ranks else None
    mrr = 1.0 / first_rel if first_rel else 0.0

    return QueryResult(
        query_id=query_id,
        question=question,
        expected_sources=expected_sources,
        retrieved_sources=retrieved_sources,
        relevant_ranks=relevant_ranks,
        hit_at_1=(first_rel is not None and first_rel <= 1),
        hit_at_3=(first_rel is not None and first_rel <= 3),
        hit_at_5=(first_rel is not None and first_rel <= 5),
        hit_at_10=(first_rel is not None and first_rel <= 10),
        first_relevant_rank=first_rel,
        mrr_contribution=mrr,
        latency_ms=latency_ms,
        failed=(first_rel is None),
    )
