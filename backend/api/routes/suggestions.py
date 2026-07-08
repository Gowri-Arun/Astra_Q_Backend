"""
backend/api/routes/suggestions.py
POST /suggestions — follow-up question chips for the chat UI.
"""

from fastapi import APIRouter, Depends

from backend.api.deps import rate_limited_user
from backend.api.schemas import SuggestionsRequest, SuggestionsResponse
from backend.services.suggestions_service import generate_suggestions

router = APIRouter()


@router.post("/suggestions", response_model=SuggestionsResponse)
async def suggestions(
    payload: SuggestionsRequest,
    user_id: str = Depends(rate_limited_user),
) -> SuggestionsResponse:
    return SuggestionsResponse(
        suggestions=generate_suggestions(payload.question, payload.answer)
    )
