"""
backend/api/routes/threads.py
Thread history, listing, deletion, and favorites.
"""

import re
from typing import List

from fastapi import APIRouter, Depends

from backend.api.schemas import HistoryItem, ThreadItem
from backend.auth.firebase_auth import get_current_user
from backend.session.firebase_session import (
    delete_thread,
    get_history,
    list_favorites,
    list_threads,
    toggle_favorite,
)

router = APIRouter()


def _to_thread_item(t: dict, is_favorite: bool | None = None) -> ThreadItem:
    return ThreadItem(
        thread_id=t["thread_id"],
        title=t.get("title", "New chat"),
        created_at=t.get("created_at"),
        updated_at=t.get("updated_at"),
        last_message=t.get("last_message", ""),
        message_count=t.get("message_count", 0),
        is_favorite=t.get("is_favorite", False) if is_favorite is None else is_favorite,
    )


@router.get("/thread/{thread_id}", response_model=List[HistoryItem])
async def get_thread_history(
    thread_id: str,
    user_id: str = Depends(get_current_user),
) -> List[HistoryItem]:
    if not re.match(r"^[a-zA-Z0-9_-]+$", thread_id) or len(thread_id) > 100:
        return []
    stored = get_history(user_id, thread_id)
    return [
        HistoryItem(
            role=item["role"],
            content=item["content"],
            timestamp=item.get("timestamp"),
            sources_json=item.get("sources_json", "[]"),
            mode=item.get("mode", ""),
        )
        for item in stored
    ]


@router.get("/threads", response_model=List[ThreadItem])
async def get_threads(user_id: str = Depends(get_current_user)) -> List[ThreadItem]:
    return [_to_thread_item(t) for t in list_threads(user_id)]


@router.delete("/threads/{thread_id}")
async def remove_thread(thread_id: str, user_id: str = Depends(get_current_user)):
    deleted = delete_thread(user_id, thread_id)
    return {"success": deleted}


@router.post("/threads/{thread_id}/favorite")
async def toggle_thread_favorite(thread_id: str, user_id: str = Depends(get_current_user)):
    result = toggle_favorite(user_id, thread_id)
    if result is None:
        return {"error": "Thread not found", "is_favorite": False}
    return {"is_favorite": result}


@router.get("/threads/favorites", response_model=List[ThreadItem])
async def get_favorite_threads(user_id: str = Depends(get_current_user)) -> List[ThreadItem]:
    return [_to_thread_item(t, is_favorite=True) for t in list_favorites(user_id)]
