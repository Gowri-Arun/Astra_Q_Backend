"""
evaluation/core/__init__.py
Public API for evaluation core modules.
"""
from evaluation.core.metrics import (
    AggregateMetrics,
    QueryResult,
    compute_aggregate_metrics,
    compute_mrr,
    compute_recall_at_k,
    evaluate_query,
)
from evaluation.core.source_matching import (
    any_source_matches,
    normalize_for_bm25,
    normalize_for_dense,
)
from evaluation.core.dataset import (
    get_question_by_id,
    get_retrieval_eligible,
    load_dataset,
)
from evaluation.core.splits import (
    BenchmarkSplit,
    load_split,
    validate_split,
)
from evaluation.core.config import (
    DATASET_PATH,
    SPLIT_PATH,
    RETRIEVAL_K_VALUES,
    SPLIT_SEED,
)
from evaluation.core.retrieval import (
    STRATEGIES,
    bm25_search,
    dense_search,
    fusion_search,
    timed_search,
)
from evaluation.core.reporting import (
    generate_heldout_report,
    generate_strategy_comparison_table,
)

__all__ = [
    "AggregateMetrics",
    "QueryResult",
    "compute_aggregate_metrics",
    "compute_mrr",
    "compute_recall_at_k",
    "evaluate_query",
    "any_source_matches",
    "normalize_for_bm25",
    "normalize_for_dense",
    "get_question_by_id",
    "get_retrieval_eligible",
    "load_dataset",
    "BenchmarkSplit",
    "load_split",
    "validate_split",
    "DATASET_PATH",
    "SPLIT_PATH",
    "RETRIEVAL_K_VALUES",
    "SPLIT_SEED",
    "STRATEGIES",
    "bm25_search",
    "dense_search",
    "fusion_search",
    "timed_search",
    "generate_heldout_report",
    "generate_strategy_comparison_table",
]
