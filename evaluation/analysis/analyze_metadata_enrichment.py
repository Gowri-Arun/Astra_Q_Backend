#!/usr/bin/env python3
"""
evaluation/evaluate_metadata.py
Test whether adding verified document metadata improves retrieval.

Builds an experimental index where each chunk is prefixed with available metadata:
  Document: <title>
  Source: <filename>
  Section: <heading>
  Entities: <verified satellite, product, payload, parameter names>

Compares:
- Original dense index
- Metadata-enriched dense index
- Metadata-enriched dense + BM25 fusion
"""
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.core.source_matching import any_source_matches, normalize_source_full
from rag_pipeline.query_normalization import normalize_for_bm25, normalize_for_dense
from rag_pipeline.bm25_retriever import BM25Retriever
from rag_pipeline.hybrid_retriever import reciprocal_rank_fusion
from rag_pipeline.retrieve import _get_vectorstore, _expand_query, EMBEDDING_MODEL_NAME

EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
SPLIT_PATH = EVAL_DIR / "config" / "benchmark_split.json"
FAISS_FOLDER = ROOT / "rag_pipeline" / "faiss_store"


def load_dev_questions():
    """Load development set questions."""
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["dev_questions"]


def extract_metadata_from_text(text):
    """Extract potential metadata from chunk text."""
    import re

    metadata = {
        "title": "",
        "section": "",
        "entities": [],
    }

    # Look for section headers (lines that look like headings)
    lines = text.split("\n")
    for line in lines[:3]:
        line = line.strip()
        if len(line) < 100 and (line.isupper() or re.match(r"^\d+\.?\s", line)):
            metadata["section"] = line[:100]
            break

    # Extract satellite names
    satellite_patterns = [
        r"\b(INSAT-3D(?:R|S)?)\b",
        r"\b(Kalpana-\d)\b",
        r"\b(Oceansat-\d)\b",
        r"\b(ScatSat-\d)\b",
        r"\b(Megha-Tropiques)\b",
        r"\b(SARAL-AltiKa)\b",
        r"\b(Cartosat-\d)\b",
        r"\b(GSAT-\d+)\b",
        r"\b(EOS-\d+)\b",
    ]
    for pattern in satellite_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        metadata["entities"].extend(matches)

    # Extract product/parameter terms
    param_patterns = [
        r"\b(SST|Sea Surface Temperature)\b",
        r"\b(UTH|Upper Tropospheric Humidity)\b",
        r"\b(AMV|Atmospheric Motion Vector)\b",
        r"\b(OLR|Outgoing Longwave Radiation)\b",
        r"\b(NDVI)\b",
        r"\b(AOD|Aerosol Optical Depth)\b",
        r"\b(CHL|Chlorophyll)\b",
        r"\b(rainfall|precipitation)\b",
    ]
    for pattern in param_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        metadata["entities"].extend(matches)

    metadata["entities"] = list(set(metadata["entities"]))[:5]
    return metadata


def enrich_chunk_text(original_text, source, metadata):
    """Add metadata prefix to chunk text."""
    parts = []

    if source:
        parts.append(f"Source: {source}")

    if metadata.get("section"):
        parts.append(f"Section: {metadata['section']}")

    if metadata.get("entities"):
        parts.append(f"Entities: {', '.join(metadata['entities'])}")

    if parts:
        return "\n".join(parts) + "\n\n" + original_text
    return original_text


def build_enriched_bm25_index(chunks_with_metadata):
    """Build BM25 index from enriched chunks."""
    corpus_texts = [c["enriched_text"] for c in chunks_with_metadata]
    tokenized_corpus = [text.lower().split() for text in corpus_texts]

    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, chunks_with_metadata


def bm25_search_enriched(bm25, chunks, query, k=10):
    """Search enriched BM25 index."""
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    import numpy as np
    top_k_indices = np.argsort(scores)[::-1][:k]

    results = []
    for rank, idx in enumerate(top_k_indices):
        if scores[idx] > 0:
            chunk = chunks[idx]
            results.append({
                "id": chunk["id"],
                "source": chunk.get("source", ""),
                "text": chunk.get("original_text", ""),
                "score": float(scores[idx]),
                "rank": rank + 1,
            })

    return results


def dense_search_with_vectorstore(vectorstore, query, k=10):
    """Search using a specific vectorstore."""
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


def evaluate_strategy_on_questions(search_fn, questions, k=10):
    """Evaluate a search function on a set of questions."""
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
            results = search_fn(q_text, k=k)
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
        "failures": failures,
        "n_questions": n,
    }


def main():
    print("Loading development questions...")
    dev_questions = load_dev_questions()
    print(f"Development set: {len(dev_questions)} questions")

    # Load original FAISS index
    print("\nLoading original FAISS index...")
    original_vs = _get_vectorstore()

    # Get chunks from original index
    import pickle
    index_pkl = FAISS_FOLDER / "index.pkl"
    with open(index_pkl, "rb") as f:
        docstore, index_to_docstore_id = pickle.load(f)

    original_chunks = []
    for doc_id, doc in docstore._dict.items():
        original_chunks.append({
            "id": str(doc_id),
            "source": doc.metadata.get("source", ""),
            "original_text": doc.page_content,
            "text": doc.page_content,
        })

    print(f"Original chunks: {len(original_chunks)}")

    # Build enriched chunks
    print("Building metadata-enriched chunks...")
    enriched_chunks = []
    for chunk in original_chunks:
        metadata = extract_metadata_from_text(chunk["original_text"])
        enriched_text = enrich_chunk_text(
            chunk["original_text"],
            chunk["source"],
            metadata
        )
        enriched_chunks.append({
            **chunk,
            "enriched_text": enriched_text,
            "metadata": metadata,
        })

    # Build enriched BM25 index
    print("Building enriched BM25 index...")
    enriched_bm25, enriched_chunks_data = build_enriched_bm25_index(enriched_chunks)
    print(f"Enriched BM25 index: {len(enriched_chunks)} chunks")

    # Measure index size
    original_size = os.path.getsize(index_pkl) if index_pkl.exists() else 0
    enriched_size = len(json.dumps(enriched_chunks).encode())
    print(f"Original index size: {original_size / 1024:.1f} KB")
    print(f"Enriched chunks size: {enriched_size / 1024:.1f} KB")

    # Define strategies
    strategies = {
        "original_dense": lambda q, k: dense_search_with_vectorstore(original_vs, q, k),
        "enriched_bm25": lambda q, k: bm25_search_enriched(
            enriched_bm25, enriched_chunks_data, normalize_for_bm25(q), k
        ),
        "enriched_fusion": lambda q, k: _enriched_fusion_search(
            q, k, original_vs, enriched_bm25, enriched_chunks_data
        ),
    }

    results = {}
    for name, fn in strategies.items():
        print(f"\nEvaluating: {name}")
        metrics = evaluate_strategy_on_questions(fn, dev_questions)
        results[name] = metrics
        print(f"  R@5: {metrics['recall@5']:.1%}, R@10: {metrics['recall@10']:.1%}, "
              f"MRR: {metrics['mrr']:.4f}, Median: {metrics['median_latency_ms']:.1f}ms")

    # Save results
    results["metadata"] = {
        "original_chunks": len(original_chunks),
        "original_size_kb": original_size / 1024,
        "enriched_size_kb": enriched_size / 1024,
    }

    results_path = RESULTS_DIR / "metadata_enrichment_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return results


def _enriched_fusion_search(query, k, original_vs, enriched_bm25, enriched_chunks):
    """Fusion of original dense + enriched BM25."""
    dense_results = dense_search_with_vectorstore(original_vs, query, k)
    bm25_results = bm25_search_enriched(
        enriched_bm25, enriched_chunks, normalize_for_bm25(query), k
    )

    if dense_results and bm25_results:
        return reciprocal_rank_fusion([dense_results, bm25_results], k=60)[:k]
    elif dense_results:
        return dense_results[:k]
    elif bm25_results:
        return bm25_results[:k]
    return []


if __name__ == "__main__":
    main()
