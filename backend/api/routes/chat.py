"""
backend/api/routes/chat.py
POST /chat — the main conversational endpoint.
"""

from fastapi import APIRouter, Depends

from backend.api.deps import rate_limited_user
from backend.api.schemas import ChatRequest, ChatResponse
from backend.services.chat_service import handle_chat

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    user_id: str = Depends(rate_limited_user),
) -> ChatResponse:
    return handle_chat(user_id, payload)
