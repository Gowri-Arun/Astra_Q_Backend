"""
backend/api/routes/kg.py
Knowledge graph exploration endpoints (authenticated + rate limited).
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from backend.api.deps import rate_limited_user
from backend.session.neo4j_session import (
    get_kg_graph_data,
    get_kg_products,
    get_kg_satellite_detail,
    get_kg_satellites,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/kg/graph")
async def kg_graph(user_id: str = Depends(rate_limited_user)):
    try:
        return get_kg_graph_data()
    except Exception as e:
        logger.error("KG graph fetch failed: %s", e)
        return {"nodes": [], "edges": [], "error": str(e)}


@router.get("/kg/satellites")
async def kg_satellites(user_id: str = Depends(rate_limited_user)):
    try:
        return get_kg_satellites()
    except Exception as e:
        logger.error("KG satellites fetch failed: %s", e)
        raise HTTPException(status_code=503, detail="Knowledge graph unavailable")


@router.get("/kg/satellites/{name}")
async def kg_satellite_detail(name: str, user_id: str = Depends(rate_limited_user)):
    if len(name) > 100:
        raise HTTPException(status_code=404, detail="Satellite not found")
    try:
        detail = get_kg_satellite_detail(name)
    except Exception as e:
        logger.error("KG satellite detail fetch failed: %s", e)
        raise HTTPException(status_code=503, detail="Knowledge graph unavailable")
    if detail is None:
        raise HTTPException(status_code=404, detail="Satellite not found")
    return detail


@router.get("/kg/products")
async def kg_products_endpoint(
    satellite: Optional[str] = None,
    user_id: str = Depends(rate_limited_user),
):
    try:
        return get_kg_products(satellite)
    except Exception as e:
        logger.error("KG products fetch failed: %s", e)
        raise HTTPException(status_code=503, detail="Knowledge graph unavailable")
