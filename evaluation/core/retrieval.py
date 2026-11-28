"""
evaluation/core/retrieval.py
Retrieval strategy implementations for evaluation.
"""
import time
from typing import Dict, List, Optional, Tuple

from evaluation.core.config import (
    RRF_K,
    DENSE_WEIGHT,
    BM25_WEIGHT,
)


def dense_search(query: str, k: int = 10) -> List[Dict]:
    """FAISS dense retrieval."""
    from rag_pipeline.retrieve import _get_vectorstore, _expand_query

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


def bm25_search(query: str, k: int = 10) -> List[Dict]:
    """BM25 lexical retrieval."""
    from rag_pipeline.bm25_retriever import bm25_search as _bm25_search
    return _bm25_search(query, k=k)


def fusion_search(
    query: str,
    k: int = 10,
    normalize: bool = False,
    entity_expand: bool = False,
) -> List[Dict]:
    """FAISS + BM25 fusion with reciprocal-rank fusion."""
    from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion
    from evaluation.core.source_matching import normalize_for_bm25, normalize_for_dense
    from rag_pipeline.query_normalization import normalize_query

    dense_q = normalize_for_dense(query) if normalize else query
    bm25_q = normalize_for_bm25(query) if normalize else query

    if entity_expand:
        norm = normalize_query(query)
        entity_terms = " ".join(norm.entities_found)
        dense_q = f"{query} {entity_terms}".strip()

    dense_results = dense_search(dense_q, k=k)
    bm25_results = bm25_search(bm25_q, k=k)

    if dense_results and bm25_results:
        return reciprocal_rank_fusion(
            [dense_results, bm25_results],
            k=RRF_K,
            weights=[DENSE_WEIGHT, BM25_WEIGHT],
        )[:k]
    elif dense_results:
        return dense_results[:k]
    elif bm25_results:
        return bm25_results[:k]
    return []


def timed_search(search_fn, query: str, k: int = 10) -> Tuple[List[Dict], float]:
    """Run a search function and measure latency."""
    start = time.perf_counter()
    results = search_fn(query, k=k)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return results, elapsed_ms


STRATEGIES = {
    "dense_raw": lambda q, k: dense_search(q, k),
    "dense_normalized": lambda q, k: dense_search(
        __import__("evaluation.core.source_matching", fromlist=["normalize_for_dense"]).normalize_for_dense(q), k
    ),
    "bm25": lambda q, k: bm25_search(q, k),
    "fusion_raw": lambda q, k: fusion_search(q, k, normalize=False),
    "fusion_normalized": lambda q, k: fusion_search(q, k, normalize=True),
    "fusion_entity": lambda q, k: fusion_search(q, k, normalize=True, entity_expand=True),
}
