"""
backend/api/schemas.py
Pydantic models shared across API routers.
"""

import re
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator

from backend.api.router_logic import Mode


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: Optional[str] = None
    message: str
    history: List[ChatMessage] = []
    locale: Optional[str] = "en"

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Message must not be empty")
        if len(v) > 4000:
            raise ValueError("Message too long (max 4000 characters)")
        return v

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if len(v) > 100:
            raise ValueError("thread_id too long (max 100 characters)")
        if not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError("thread_id contains invalid characters")
        return v


class Source(BaseModel):
    source: str
    content_preview: str
    page: Optional[int] = None
    cypher: Optional[str] = None
    rows: Optional[Any] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    mode: Mode
    thread_id: Optional[str] = None
    error: Optional[str] = None
    gemini_used: bool = False
    cache_hit: bool = False
    kg_status: Optional[str] = None
    kg_records_count: Optional[int] = None
    kg_filtered_count: Optional[int] = None


class HistoryItem(BaseModel):
    role: str
    content: str
    timestamp: Optional[Any] = None
    sources_json: str = "[]"
    mode: str = ""


class ThreadItem(BaseModel):
    thread_id: str
    title: str
    created_at: Optional[Any] = None
    updated_at: Optional[Any] = None
    last_message: str
    message_count: int
    is_favorite: bool = False


class PreferencesModel(BaseModel):
    display_name: str = ""
    voice_responses: bool = False
    system_persona: str = "standard"
    llm_temperature: float = 0.2


class PreferencesUpdate(BaseModel):
    display_name: Optional[str] = None
    voice_responses: Optional[bool] = None
    system_persona: Optional[str] = None
    llm_temperature: Optional[float] = None


class FeedbackRequest(BaseModel):
    rating: int
    text: str = ""
    thread_id: Optional[str] = None

    @field_validator("rating")
    @classmethod
    def validate_rating(cls, v: int) -> int:
        if v < 1 or v > 5:
            raise ValueError("Rating must be between 1 and 5")
        return v


class SearchResult(BaseModel):
    thread_id: str
    thread_title: str
    role: str
    content: str
    timestamp: Optional[str] = None


class DocSearchResult(BaseModel):
    source: str
    content_preview: str
    score: Optional[float] = None


class SuggestionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str

    @field_validator("question", "answer")
    @classmethod
    def validate_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field must not be empty")
        if len(v) > 8000:
            raise ValueError("Field too long (max 8000 characters)")
        return v


class SuggestionsResponse(BaseModel):
    suggestions: List[str]


class ShareResponse(BaseModel):
    share_token: str


class SharedMessage(BaseModel):
    role: str
    content: str
    timestamp: Optional[Any] = None
    sources_json: str = "[]"
    mode: str = ""


class SharedThread(BaseModel):
    title: str
    created_at: Optional[Any] = None
    messages: List[SharedMessage]
