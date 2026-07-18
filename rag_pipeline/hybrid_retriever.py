"""
rag_pipeline/hybrid_retriever.py
Reciprocal-rank fusion (RRF) combining FAISS dense and BM25 lexical retrieval.

Deduplicates by canonical chunk ID and preserves source metadata, dense rank/score,
BM25 rank/score, and fused RRF score.
"""
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_hybrid_retriever = None


def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[Dict]:
    """
    Combine multiple ranked lists using Reciprocal-Rank Fusion.

    RRF score = sum( weight_i / (k + rank_i) ) for each list i.

    Args:
        ranked_lists: List of ranked result lists. Each list contains dicts
                      with at least 'id' key.
        k: RRF parameter (higher = less weight to top ranks, default 60).
        weights: Optional weights for each ranked list. Default equal weights.

    Returns:
        Fused list sorted by descending RRF score, deduplicated by 'id'.
    """
    if not ranked_lists:
        return []

    n_lists = len(ranked_lists)
    if weights is None:
        weights = [1.0 / n_lists] * n_lists
    else:
        # Normalize weights to sum to 1
        total = sum(weights)
        weights = [w / total for w in weights]

    # Accumulate RRF scores per chunk ID
    rrf_scores: Dict[str, float] = {}
    chunk_data: Dict[str, Dict] = {}  # Store metadata from first occurrence
    dense_ranks: Dict[str, int] = {}
    bm25_ranks: Dict[str, int] = {}
    dense_scores: Dict[str, float] = {}
    bm25_scores: Dict[str, float] = {}

    for list_idx, ranked_list in enumerate(ranked_lists):
        weight = weights[list_idx]
        for rank, item in enumerate(ranked_list):
            chunk_id = item["id"]
            rrf_score = weight / (k + rank + 1)  # rank is 1-indexed

            if chunk_id in rrf_scores:
                rrf_scores[chunk_id] += rrf_score
            else:
                rrf_scores[chunk_id] = rrf_score
                chunk_data[chunk_id] = item

            # Track ranks and scores per retrieval source
            if list_idx == 0:  # Dense (FAISS)
                dense_ranks[chunk_id] = rank + 1
                dense_scores[chunk_id] = item.get("score", 0.0)
            elif list_idx == 1:  # BM25
                bm25_ranks[chunk_id] = rank + 1
                bm25_scores[chunk_id] = item.get("score", 0.0)

    # Sort by RRF score
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    results = []
    for rank, chunk_id in enumerate(sorted_ids):
        item = chunk_data[chunk_id]
        results.append({
            "id": chunk_id,
            "source": item.get("source", ""),
            "text": item.get("text", ""),
            "rrf_score": rrf_scores[chunk_id],
            "rank": rank + 1,
            "dense_rank": dense_ranks.get(chunk_id),
            "dense_score": dense_scores.get(chunk_id),
            "bm25_rank": bm25_ranks.get(chunk_id),
            "bm25_score": bm25_scores.get(chunk_id),
        })

    return results


class HybridRetriever:
    """Hybrid retriever combining FAISS dense and BM25 lexical retrieval."""

    def __init__(
        self,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ):
        """
        Args:
            rrf_k: RRF parameter (higher = less weight to top ranks).
            dense_weight: Weight for dense retrieval results.
            bm25_weight: Weight for BM25 retrieval results.
        """
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def search(
        self,
        query: str,
        k: int = 10,
        dense_query: Optional[str] = None,
        bm25_query: Optional[str] = None,
    ) -> List[Dict]:
        """
        Search using hybrid dense + BM25 with RRF fusion.

        Args:
            query: Original query (used for both if specific queries not provided).
            k: Number of results to return.
            dense_query: Optional separate query for dense retrieval.
            bm25_query: Optional separate query for BM25 retrieval.

        Returns:
            Fused results sorted by RRF score.
        """
        from rag_pipeline.bm25_retriever import bm25_search
        from rag_pipeline.retrieve import _get_vectorstore, _expand_query

        dense_q = dense_query or query
        bm25_q = bm25_query or query

        # Dense retrieval
        try:
            vectorstore = _get_vectorstore()
            dense_results = vectorstore.similarity_search_with_score(
                _expand_query(dense_q), k=k
            )
            dense_list = []
            for doc, score in dense_results:
                dense_list.append({
                    "id": doc.metadata.get("source", "") + ":" + str(hash(doc.page_content)[:8]),
                    "source": doc.metadata.get("source", ""),
                    "text": doc.page_content,
                    "score": float(1.0 / (1.0 + float(score))),  # Convert L2 distance
                })
        except Exception as e:
            logger.warning("Dense retrieval failed: %s", e)
            dense_list = []

        # BM25 retrieval
        try:
            bm25_results = bm25_search(bm25_q, k=k)
            bm25_list = []
            for r in bm25_results:
                bm25_list.append({
                    "id": r["id"],
                    "source": r.get("source", ""),
                    "text": r.get("text", ""),
                    "score": r.get("score", 0.0),
                })
        except Exception as e:
            logger.warning("BM25 retrieval failed: %s", e)
            bm25_list = []

        # Fuse with RRF
        if dense_list and bm25_list:
            results = reciprocal_rank_fusion(
                [dense_list, bm25_list],
                k=self.rrf_k,
                weights=[self.dense_weight, self.bm25_weight],
            )
        elif dense_list:
            # Only dense available
            for i, r in enumerate(dense_list):
                r["rrf_score"] = r.get("score", 0.0)
                r["rank"] = i + 1
            results = dense_list
        elif bm25_list:
            # Only BM25 available
            for i, r in enumerate(bm25_list):
                r["rrf_score"] = r.get("score", 0.0)
                r["rank"] = i + 1
            results = bm25_list
        else:
            results = []

        return results[:k]

    def search_with_dedup(
        self,
        query: str,
        k: int = 10,
        dense_query: Optional[str] = None,
        bm25_query: Optional[str] = None,
    ) -> List[Dict]:
        """
        Search with canonical source deduplication.

        Merges results from the same source, keeping the highest-scoring chunk.
        """
        results = self.search(query, k=k * 2, dense_query=dense_query, bm25_query=bm25_query)

        # Deduplicate by source
        seen_sources: Set[str] = set()
        deduped = []
        for r in results:
            source = r.get("source", "")
            if source not in seen_sources:
                seen_sources.add(source)
                deduped.append(r)

        return deduped[:k]


def get_hybrid_retriever(
    rrf_k: int = 60,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
) -> HybridRetriever:
    """Get or create the hybrid retriever (thread-safe)."""
    global _hybrid_retriever

    if _hybrid_retriever is not None:
        return _hybrid_retriever

    with _lock:
        if _hybrid_retriever is not None:
            return _hybrid_retriever

        _hybrid_retriever = HybridRetriever(
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )
        return _hybrid_retriever


def hybrid_search(
    query: str,
    k: int = 10,
    rrf_k: int = 60,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
    dense_query: Optional[str] = None,
    bm25_query: Optional[str] = None,
) -> List[Dict]:
    """Convenience function for hybrid search."""
    retriever = get_hybrid_retriever(rrf_k, dense_weight, bm25_weight)
    return retriever.search(query, k, dense_query, bm25_query)
