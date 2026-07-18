"""
rag_pipeline/bm25_retriever.py
Lightweight BM25 lexical retriever over the same 6,347 indexed chunks.

Uses rank_bm25 for deterministic indexing with no external services.
Shares chunk IDs and source metadata with the FAISS index.
"""
import logging
import os
import pickle
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
FAISS_FOLDER = os.path.join(os.path.dirname(__file__), "faiss_store")
BM25_INDEX_PATH = os.path.join(FAISS_FOLDER, "bm25_index.pkl")

_lock = threading.Lock()
_bm25_index = None
_bm25_corpus = None


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    return text.lower().split()


class BM25Retriever:
    """BM25 retriever that shares chunk metadata with FAISS."""

    def __init__(self, chunks: List[Dict], corpus_texts: List[str]):
        """
        Args:
            chunks: List of dicts with 'id', 'source', 'text' keys
            corpus_texts: Tokenized corpus texts aligned with chunks
        """
        self.chunks = chunks
        self.corpus_texts = corpus_texts
        self.tokenized_corpus = [_tokenize(text) for text in corpus_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self._chunk_ids = [c["id"] for c in chunks]

    def search(self, query: str, k: int = 10) -> List[Dict]:
        """
        Search for top-k chunks matching the query.

        Returns:
            List of dicts with 'id', 'source', 'text', 'score', 'rank'
        """
        if not query or not query.strip():
            return []

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_k_indices = np.argsort(scores)[::-1][:k]

        results = []
        for rank, idx in enumerate(top_k_indices):
            if scores[idx] > 0:  # Only include positive scores
                chunk = self.chunks[idx]
                results.append({
                    "id": chunk["id"],
                    "source": chunk.get("source", ""),
                    "text": chunk.get("text", ""),
                    "score": float(scores[idx]),
                    "rank": rank + 1,
                })

        return results

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Get a chunk by its ID."""
        if chunk_id in self._chunk_ids:
            idx = self._chunk_ids.index(chunk_id)
            return self.chunks[idx]
        return None


def _load_faiss_chunks() -> List[Dict]:
    """Load chunks from the FAISS index's docstore."""
    import sys
    sys.path.insert(0, str(ROOT_DIR))

    from langchain_community.vectorstores import FAISS as LC_FAISS

    # Load the FAISS index to get chunk metadata
    faiss_path = Path(FAISS_FOLDER)
    index_file = faiss_path / "index.pkl"

    if not index_file.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_file}")

    # Load the pickle file which contains (docstore, index_to_docstore_id)
    with open(index_file, "rb") as f:
        docstore, index_to_docstore_id = pickle.load(f)

    chunks = []
    for doc_id, doc in docstore._dict.items():
        chunks.append({
            "id": str(doc_id),
            "source": doc.metadata.get("source", ""),
            "text": doc.page_content,
        })

    logger.info("Loaded %d chunks from FAISS index", len(chunks))
    return chunks


def build_bm25_index(chunks: Optional[List[Dict]] = None) -> BM25Retriever:
    """Build BM25 index from FAISS chunks (deterministic rebuild)."""
    if chunks is None:
        chunks = _load_faiss_chunks()

    corpus_texts = [c["text"] for c in chunks]
    return BM25Retriever(chunks, corpus_texts)


def save_bm25_index(retriever: BM25Retriever, path: str = BM25_INDEX_PATH) -> None:
    """Save BM25 index to disk for fast loading."""
    data = {
        "chunks": retriever.chunks,
        "corpus_texts": retriever.corpus_texts,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)
    logger.info("Saved BM25 index to %s", path)


def load_bm25_index(path: str = BM25_INDEX_PATH) -> Optional[BM25Retriever]:
    """Load BM25 index from disk. Returns None if not found."""
    global _bm25_index

    if _bm25_index is not None:
        return _bm25_index

    if not os.path.exists(path):
        return None

    with open(path, "rb") as f:
        data = pickle.load(f)

    retriever = BM25Retriever(data["chunks"], data["corpus_texts"])
    _bm25_index = retriever
    logger.info("Loaded BM25 index from %s (%d chunks)", path, len(data["chunks"]))
    return retriever


def get_bm25_retriever() -> BM25Retriever:
    """Get or build the BM25 retriever (thread-safe lazy load)."""
    global _bm25_index

    if _bm25_index is not None:
        return _bm25_index

    with _lock:
        if _bm25_index is not None:
            return _bm25_index

        # Try loading from disk
        retriever = load_bm25_index()
        if retriever is not None:
            _bm25_index = retriever
            return _bm25_index

        # Build from FAISS chunks
        logger.info("Building BM25 index from FAISS chunks...")
        _bm25_index = build_bm25_index()
        save_bm25_index(_bm25_index)
        return _bm25_index


def bm25_search(query: str, k: int = 10) -> List[Dict]:
    """Convenience function for BM25 search."""
    retriever = get_bm25_retriever()
    return retriever.search(query, k=k)
