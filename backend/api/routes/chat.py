import os
import re
import uuid
import time
import json
import logging

from fastapi import APIRouter, Depends, Request, UploadFile, File, Query
from pydantic import BaseModel, ConfigDict, field_validator
from typing import List, Literal, Optional, Any

from rag_pipeline.retrieve import run_rag_pipeline
from backend.api.router_logic import (
    decide_mode, Mode, needs_gemini,
    is_greeting, is_standalone_greeting, strip_leading_greeting,
    is_memory_write, is_memory_recall,
    is_memory_intent, is_domain_followup,
    handle_greeting, handle_memory_write, handle_memory_recall,
)
from backend.api.glossary import lookup_glossary
from backend.answer_cache import get_cached_answer, set_cached_answer
from backend.session.firebase_session import (
    append_message,
    get_history,
    create_or_update_thread,
    list_threads,
    delete_thread,
    toggle_favorite,
    list_favorites,
    get_or_create_preferences,
    update_preferences,
    submit_feedback,
    search_messages,
    save_trace,
)
from backend.session.neo4j_session import (
    get_kg_graph_data,
    get_kg_satellites,
    get_kg_products,
)
from backend.auth.firebase_auth import get_current_user
from backend.rate_limit import check_rate_limit, get_rate_limit_headers

logger = logging.getLogger(__name__)
router = APIRouter()

_enable_kg = os.getenv("ENABLE_KG", "true").strip().lower() in ("true", "1", "yes", "on")

if not _enable_kg:
    logger.warning("ENABLE_KG is disabled — KG queries will be handled by RAG only.")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: Optional[str] = None
    message: str
    history: List[ChatMessage] = []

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


class ThreadItem(BaseModel):
    thread_id: str
    title: str
    created_at: Optional[Any] = None
    updated_at: Optional[Any] = None
    last_message: str
    message_count: int
    is_favorite: bool = False


class PreferencesModel(BaseModel):
    theme: str = "dark"
    language: str = "en"
    display_name: str = ""


class PreferencesUpdate(BaseModel):
    theme: Optional[str] = None
    language: Optional[str] = None
    display_name: Optional[str] = None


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


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> ChatResponse:
    check_rate_limit(user_id)
    start_time = time.time()

    thread_id = payload.thread_id or f"thread_{uuid.uuid4().hex[:12]}"
    mode = decide_mode(payload.message)

    if mode == Mode.CHAT:
        append_message(user_id, thread_id, "user", payload.message)

        if is_greeting(payload.message):
            answer = handle_greeting(payload.message)
        elif is_memory_write(payload.message):
            answer = handle_memory_write(payload.message)
        elif is_memory_recall(payload.message):
            stored_history = get_history(user_id, thread_id)
            answer = handle_memory_recall(payload.message, stored_history) or (
                "I don't have any relevant information from our conversation. "
                "You can ask me about MOSDAC satellite data, or tell me to remember something."
            )
        else:
            answer = "I'm not sure how to respond to that. I can help with MOSDAC satellite data questions, or you can ask me to remember something."

        append_message(user_id, thread_id, "assistant", answer)
        create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)

        _save_trace_best_effort(start_time, user_id, payload.message, mode.value, False)
        return ChatResponse(
            answer=answer, sources=[], mode=mode,
            gemini_used=False, cache_hit=False,
            kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
        )

    glossary_match = lookup_glossary(payload.message)
    if glossary_match:
        term, glossary_answer = glossary_match
        cache_key_msg = f"glossary:{term}"
        cached = get_cached_answer(cache_key_msg, "glossary")
        if cached:
            append_message(user_id, thread_id, "user", payload.message)
            append_message(user_id, thread_id, "assistant", cached["answer"])
            create_or_update_thread(user_id, thread_id, payload.message, cached["answer"], increment_by=2)
            _save_trace_best_effort(start_time, user_id, payload.message, "glossary", True)
            return ChatResponse(
                answer=cached["answer"], sources=[], mode=Mode.CHAT,
                gemini_used=False, cache_hit=True,
                kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
            )

        append_message(user_id, thread_id, "user", payload.message)
        append_message(user_id, thread_id, "assistant", glossary_answer)
        create_or_update_thread(user_id, thread_id, payload.message, glossary_answer, increment_by=2)
        set_cached_answer(cache_key_msg, "glossary", {"answer": glossary_answer})
        _save_trace_best_effort(start_time, user_id, payload.message, "glossary", False)
        return ChatResponse(
            answer=glossary_answer, sources=[], mode=Mode.CHAT,
            gemini_used=False, cache_hit=False,
            kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
        )

    if mode == Mode.KG:
        append_message(user_id, thread_id, "user", payload.message)
        kg_result, kg_status, kg_error, kg_records_count, kg_filtered_count = _try_kg(user_id, thread_id, payload.message)

        if kg_result and kg_records_count > 0 and kg_result.get("answer"):
            answer = kg_result["answer"]
            append_message(user_id, thread_id, "assistant", answer)
            create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)
            _save_trace_best_effort(start_time, user_id, payload.message, mode.value, False)
            return ChatResponse(
                answer=answer,
                sources=[Source(source="Knowledge Graph", content_preview=f"Filtered results: {kg_filtered_count} records.", cypher=kg_result.get("cypher"), rows=kg_filtered_count)],
                mode=Mode.KG, gemini_used=False, cache_hit=False,
                kg_status=kg_status, kg_records_count=kg_records_count, kg_filtered_count=kg_filtered_count,
            )

        if not needs_gemini(payload.message):
            answer = "I couldn't find relevant information for your question in the knowledge graph. Please try rephrasing or ask about a specific satellite or product."
            append_message(user_id, thread_id, "assistant", answer)
            create_or_update_thread(user_id, thread_id, payload.message, answer, increment_by=2)
            _save_trace_best_effort(start_time, user_id, payload.message, mode.value, False)
            return ChatResponse(
                answer=answer, sources=[], mode=Mode.KG,
                error=kg_error or "no_results", gemini_used=False, cache_hit=False,
                kg_status=kg_status, kg_records_count=0, kg_filtered_count=0,
            )

    cached = get_cached_answer(payload.message, mode.value)
    if cached:
        append_message(user_id, thread_id, "user", payload.message)
        append_message(user_id, thread_id, "assistant", cached["answer"])
        create_or_update_thread(user_id, thread_id, payload.message, cached["answer"], increment_by=2)
        _save_trace_best_effort(start_time, user_id, payload.message, mode.value, True)
        return ChatResponse(
            answer=cached["answer"],
            sources=[Source(**s) if isinstance(s, dict) else s for s in cached.get("sources", [])],
            mode=Mode(cached.get("mode", mode.value)),
            error=cached.get("error"), gemini_used=True, cache_hit=True,
            kg_status=cached.get("kg_status"),
            kg_records_count=cached.get("kg_records_count"),
            kg_filtered_count=cached.get("kg_filtered_count"),
        )

    if not mode == Mode.KG:
        append_message(user_id, thread_id, "user", payload.message)
    stored_history = get_history(user_id, thread_id)

    kg_result = None
    rag_result = None
    kg_status = "disabled"
    kg_error = None
    kg_records_count = 0
    kg_filtered_count = 0

    if mode in (Mode.KG, Mode.BOTH):
        kg_result, kg_status, kg_error, kg_records_count, kg_filtered_count = _try_kg(user_id, thread_id, payload.message)

    gemini_used = False
    if mode in (Mode.RAG, Mode.BOTH):
        try:
            rag_history = stored_history if is_domain_followup(payload.message, stored_history) else None
            rag_result = run_rag_pipeline(payload.message, history=rag_history)
            gemini_used = rag_result.get("error") != "gemini_quota_exhausted"
        except Exception as e:
            logger.error("RAG pipeline failed: %s", e)
            rag_result = {"answer": "An unexpected error occurred. Please try again later.", "sources": [], "error": "rag_pipeline_error"}

    response = _fuse_results(mode, kg_result, rag_result, kg_status, kg_error, kg_records_count, kg_filtered_count, gemini_used)

    append_message(user_id, thread_id, "assistant", response.answer)
    create_or_update_thread(user_id, thread_id, payload.message, response.answer, increment_by=2)

    all_sources = [s.model_dump() for s in response.sources]
    set_cached_answer(payload.message, mode.value, {
        "answer": response.answer, "sources": all_sources,
        "mode": response.mode.value, "error": response.error,
        "kg_status": response.kg_status, "kg_records_count": response.kg_records_count,
        "kg_filtered_count": response.kg_filtered_count,
    })

    _save_trace_best_effort(start_time, user_id, payload.message, response.mode.value, False)
    return response


def _try_kg(user_id, thread_id, message):
    kg_result = None
    kg_status = "disabled"
    kg_error = None
    kg_records_count = 0
    kg_filtered_count = 0
    try:
        from kg_pipeline.kg_nl_demo import ask_kg
        stored_history = get_history(user_id, thread_id)
        kg_result = ask_kg(message, history=stored_history)
        kg_status = kg_result.get("status", "ok")
        kg_rows = kg_result.get("rows", [])
        if isinstance(kg_rows, list):
            kg_records_count = len(kg_rows)
        elif kg_rows:
            kg_records_count = 1
        kg_filtered_count = kg_result.get("filtered_count", kg_records_count)
    except ImportError as e:
        logger.warning("KG pipeline import failed: %s", e)
        kg_status = "connection_error"
        kg_error = "kg_connection_error"
    except Exception as e:
        logger.warning("KG pipeline failed: %s", e)
        kg_status = "connection_error"
        kg_error = "kg_connection_error"
    return kg_result, kg_status, kg_error, kg_records_count, kg_filtered_count


def _fuse_results(mode, kg_result, rag_result, kg_status, kg_error, kg_records_count, kg_filtered_count, gemini_used) -> ChatResponse:
    if mode == Mode.KG and kg_result and kg_records_count > 0:
        answer = kg_result.get("answer") or "I found related information but could not form a clear answer."
        return ChatResponse(
            answer=answer,
            sources=[Source(source="Knowledge Graph", content_preview=f"Filtered results: {kg_filtered_count} records.", cypher=kg_result.get("cypher"), rows=kg_filtered_count)],
            mode=Mode.KG, gemini_used=False, cache_hit=False,
            kg_status=kg_status, kg_records_count=kg_records_count, kg_filtered_count=kg_filtered_count,
        )

    if mode == Mode.KG and (not kg_result or kg_records_count == 0):
        if rag_result:
            answer = rag_result["answer"]
            sources = [Source(source=s.get("source", ""), content_preview=s.get("content_preview", ""), page=s.get("page")) for s in rag_result.get("sources", [])]
            return ChatResponse(answer=answer, sources=sources, mode=Mode.RAG, error=kg_error or rag_result.get("error"), gemini_used=gemini_used, cache_hit=False, kg_status=kg_status, kg_records_count=0, kg_filtered_count=0)
        answer = "I couldn't find relevant information. Please try rephrasing."
        return ChatResponse(answer=answer, sources=[], mode=mode, error=kg_error or "no_results", gemini_used=False, cache_hit=False, kg_status=kg_status, kg_records_count=0, kg_filtered_count=0)

    if mode == Mode.RAG and rag_result:
        answer = rag_result["answer"]
        sources = [Source(source=s.get("source", ""), content_preview=s.get("content_preview", ""), page=s.get("page")) for s in rag_result.get("sources", [])]
        return ChatResponse(answer=answer, sources=sources, mode=mode, error=rag_result.get("error"), gemini_used=gemini_used, cache_hit=False, kg_status="disabled", kg_records_count=0, kg_filtered_count=0)

    kg_answer = ""
    kg_sources_list: List[Source] = []
    if kg_result and kg_records_count > 0:
        kg_answer = kg_result.get("answer", "")
        if kg_filtered_count > 0:
            kg_sources_list.append(Source(source="Knowledge Graph", content_preview=f"Entity relationships: {kg_filtered_count} records.", cypher=kg_result.get("cypher"), rows=kg_filtered_count))

    rag_text = ""
    rag_sources_list: List[Source] = []
    rag_error = None
    if rag_result:
        rag_text = rag_result.get("answer", "")
        rag_error = rag_result.get("error")
        rag_sources_list = [Source(source=s.get("source", ""), content_preview=s.get("content_preview", ""), page=s.get("page")) for s in rag_result.get("sources", [])]

    if kg_answer and rag_text:
        kg_lower = kg_answer.strip().lower()
        if any(kg_lower.startswith(p) for p in ("the knowledge graph does not have", "the knowledge graph doesn't have")):
            final_answer = rag_text
        else:
            final_answer = f"{rag_text}\n\n{kg_answer}"
    elif rag_text:
        final_answer = rag_text
    elif kg_answer:
        final_answer = kg_answer
    else:
        final_answer = "I couldn't find relevant information. Please try rephrasing."
        kg_error = kg_error or "no_results"

    final_mode = Mode.BOTH if (kg_records_count > 0 and rag_result) else (Mode.KG if kg_records_count > 0 else (Mode.RAG if rag_result else mode))
    combined_error = kg_error if kg_error else rag_error

    return ChatResponse(
        answer=final_answer, sources=kg_sources_list + rag_sources_list,
        mode=final_mode, error=combined_error, gemini_used=gemini_used, cache_hit=False,
        kg_status=kg_status, kg_records_count=kg_records_count, kg_filtered_count=kg_filtered_count,
    )


def _save_trace_best_effort(start_time, user_id, query, mode, cache_hit):
    try:
        latency_ms = (time.time() - start_time) * 1000
        save_trace(str(uuid.uuid4()), user_id, query, mode, latency_ms, cache_hit)
    except Exception as e:
        logger.debug("Trace save failed: %s", e)


# ---------- Thread endpoints ----------

@router.get("/thread/{thread_id}", response_model=List[HistoryItem])
async def get_thread_history(
    thread_id: str,
    user_id: str = Depends(get_current_user),
) -> List[HistoryItem]:
    if not re.match(r"^[a-zA-Z0-9_-]+$", thread_id) or len(thread_id) > 100:
        return []
    stored = get_history(user_id, thread_id)
    return [HistoryItem(role=item["role"], content=item["content"], timestamp=item.get("timestamp")) for item in stored]


@router.get("/threads", response_model=List[ThreadItem])
async def get_threads(user_id: str = Depends(get_current_user)) -> List[ThreadItem]:
    threads = list_threads(user_id)
    return [
        ThreadItem(
            thread_id=t["thread_id"], title=t.get("title", "New chat"),
            created_at=t.get("created_at"), updated_at=t.get("updated_at"),
            last_message=t.get("last_message", ""), message_count=t.get("message_count", 0),
            is_favorite=t.get("is_favorite", False),
        ) for t in threads
    ]


@router.delete("/threads/{thread_id}")
async def remove_thread(thread_id: str, user_id: str = Depends(get_current_user)):
    deleted = delete_thread(user_id, thread_id)
    return {"success": deleted}


# ---------- Favorites ----------

@router.post("/threads/{thread_id}/favorite")
async def toggle_thread_favorite(thread_id: str, user_id: str = Depends(get_current_user)):
    result = toggle_favorite(user_id, thread_id)
    if result is None:
        return {"error": "Thread not found", "is_favorite": False}
    return {"is_favorite": result}


@router.get("/threads/favorites", response_model=List[ThreadItem])
async def get_favorite_threads(user_id: str = Depends(get_current_user)) -> List[ThreadItem]:
    favs = list_favorites(user_id)
    return [
        ThreadItem(
            thread_id=t["thread_id"], title=t.get("title", "New chat"),
            created_at=t.get("created_at"), updated_at=t.get("updated_at"),
            last_message=t.get("last_message", ""), message_count=t.get("message_count", 0),
            is_favorite=True,
        ) for t in favs
    ]


# ---------- User preferences ----------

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


# ---------- Feedback ----------

@router.post("/feedback")
async def post_feedback(body: FeedbackRequest, user_id: str = Depends(get_current_user)):
    submit_feedback(user_id, body.rating, body.text, body.thread_id)
    return {"success": True}


# ---------- Search ----------

@router.get("/search", response_model=List[SearchResult])
async def search(q: str = Query(..., min_length=1, max_length=200), user_id: str = Depends(get_current_user)) -> List[SearchResult]:
    check_rate_limit(user_id)
    results = search_messages(user_id, q)
    return [SearchResult(thread_id=r["thread_id"], thread_title=r.get("thread_title", ""), role=r["role"], content=r["content"], timestamp=r.get("timestamp")) for r in results]


# ---------- Knowledge Graph exploration ----------

@router.get("/kg/graph")
async def kg_graph(user_id: str = Depends(get_current_user)):
    check_rate_limit(user_id)
    try:
        data = get_kg_graph_data()
        return data
    except Exception as e:
        logger.error("KG graph fetch failed: %s", e)
        return {"nodes": [], "edges": [], "error": str(e)}


@router.get("/kg/satellites")
async def kg_satellites(user_id: str = Depends(get_current_user)):
    check_rate_limit(user_id)
    try:
        return get_kg_satellites()
    except Exception as e:
        logger.error("KG satellites fetch failed: %s", e)
        return []


@router.get("/kg/products")
async def kg_products_endpoint(satellite: Optional[str] = None, user_id: str = Depends(get_current_user)):
    check_rate_limit(user_id)
    try:
        return get_kg_products(satellite)
    except Exception as e:
        logger.error("KG products fetch failed: %s", e)
        return []


# ---------- File upload ----------

@router.post("/upload")
async def upload_file(file: UploadFile = File(...), user_id: str = Depends(get_current_user)):
    check_rate_limit(user_id)
    if not file.filename:
        return {"error": "No file provided"}

    max_size = 10 * 1024 * 1024  # 10MB
    content = await file.read()
    if len(content) > max_size:
        return {"error": "File too large (max 10MB)"}

    filename = file.filename.lower()
    extracted_text = ""

    try:
        if filename.endswith(".txt"):
            extracted_text = content.decode("utf-8", errors="replace")

        elif filename.endswith(".pdf"):
            import pdfplumber
            import io
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages_text = []
                for page in pdf.pages[:50]:
                    text = page.extract_text()
                    if text:
                        pages_text.append(text)
                extracted_text = "\n\n".join(pages_text)

        elif filename.endswith(".docx"):
            from docx import Document
            import io
            doc = Document(io.BytesIO(content))
            extracted_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        else:
            return {"error": f"Unsupported file type: {filename.split('.')[-1]}. Supported: txt, pdf, docx"}

    except Exception as e:
        logger.error("File extraction failed: %s", e)
        return {"error": "Failed to extract text from file"}

    extracted_text = extracted_text[:20000]

    return {
        "filename": file.filename,
        "size": len(content),
        "extracted_text": extracted_text,
        "chars": len(extracted_text),
    }
