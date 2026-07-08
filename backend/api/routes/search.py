"""
backend/api/routes/search.py
Message search (Firestore scan) — semantic document search is added in /search/docs.
"""

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.api.deps import rate_limited_user
from backend.api.schemas import DocSearchResult, SearchResult
from backend.session.firebase_session import search_messages

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/search", response_model=List[SearchResult])
async def search(
    q: str = Query(..., min_length=1, max_length=200),
    user_id: str = Depends(rate_limited_user),
) -> List[SearchResult]:
    results = search_messages(user_id, q)
    return [
        SearchResult(
            thread_id=r["thread_id"],
            thread_title=r.get("thread_title", ""),
            role=r["role"],
            content=r["content"],
            timestamp=r.get("timestamp"),
        )
        for r in results
    ]


@router.get("/search/docs", response_model=List[DocSearchResult])
async def search_docs(
    q: str = Query(..., min_length=1, max_length=200),
    k: int = Query(8, ge=1, le=20),
    user_id: str = Depends(rate_limited_user),
) -> List[DocSearchResult]:
    """Retriever-only semantic search over the MOSDAC corpus (no LLM call)."""
    try:
        from rag_pipeline.retrieve import semantic_search

        results = semantic_search(q, k=k)
    except Exception as e:
        logger.error("Semantic doc search failed: %s", e)
        raise HTTPException(status_code=503, detail="Document search unavailable")
    return [DocSearchResult(**r) for r in results]
