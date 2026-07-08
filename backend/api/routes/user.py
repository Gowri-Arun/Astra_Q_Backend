"""
backend/api/routes/user.py
User preferences and feedback.
"""

from fastapi import APIRouter, Depends

from backend.api.schemas import FeedbackRequest, PreferencesModel, PreferencesUpdate
from backend.auth.firebase_auth import get_current_user
from backend.session.firebase_session import (
    get_or_create_preferences,
    submit_feedback,
    update_preferences,
)

router = APIRouter()


@router.get("/user/me", response_model=PreferencesModel)
async def get_user_preferences(user_id: str = Depends(get_current_user)) -> PreferencesModel:
    prefs = get_or_create_preferences(user_id)
    return PreferencesModel(**prefs)


@router.patch("/user/me", response_model=PreferencesModel)
async def update_user_preferences(
    body: PreferencesUpdate,
    user_id: str = Depends(get_current_user),
) -> PreferencesModel:
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    prefs = update_preferences(user_id, updates)
    return PreferencesModel(**prefs)


@router.post("/feedback")
async def post_feedback(body: FeedbackRequest, user_id: str = Depends(get_current_user)):
    submit_feedback(user_id, body.rating, body.text, body.thread_id)
    return {"success": True}
