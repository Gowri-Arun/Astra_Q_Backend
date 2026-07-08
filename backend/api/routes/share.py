"""
backend/api/routes/share.py
Shareable read-only thread links.

POST/DELETE are owner-authenticated; GET /share/{token} is public but
IP rate limited.
"""

import re

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.api.deps import rate_limited_user
from backend.api.schemas import ShareResponse, SharedThread
from backend.rate_limit import check_rate_limit
from backend.session.firebase_session import (
    create_share,
    get_shared_thread,
    revoke_share,
)

router = APIRouter()

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{10,64}$")


@router.post("/threads/{thread_id}/share", response_model=ShareResponse)
async def share_thread(
    thread_id: str,
    user_id: str = Depends(rate_limited_user),
) -> ShareResponse:
    token = create_share(user_id, thread_id)
    if token is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return ShareResponse(share_token=token)


@router.delete("/threads/{thread_id}/share")
async def unshare_thread(
    thread_id: str,
    user_id: str = Depends(rate_limited_user),
):
    revoked = revoke_share(user_id, thread_id)
    return {"revoked": revoked}


@router.get("/share/{token}", response_model=SharedThread)
async def view_shared_thread(token: str, request: Request) -> SharedThread:
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(f"ip:{client_ip}")

    if not _TOKEN_RE.match(token):
        raise HTTPException(status_code=404, detail="Shared thread not found")

    shared = get_shared_thread(token)
    if shared is None:
        raise HTTPException(status_code=404, detail="Shared thread not found")
    return SharedThread(**shared)
