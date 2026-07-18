"""
backend/services/chat_service.py
Chat orchestration: intent routing, KG/RAG execution, result fusion,
persistence, caching, and tracing. Routers stay thin; this module owns
the business logic.
"""

import json
import logging
import time
import uuid
from typing import List, Optional, Tuple

from backend.answer_cache import get_cached_answer, set_cached_answer
from backend.api.glossary import lookup_glossary
from backend.api.router_logic import (
    Mode,
    decide_mode,
    handle_greeting,
    handle_memory_recall,
    handle_memory_write,
    is_domain_followup,
    is_greeting,
    is_memory_recall,
    is_memory_write,
    needs_gemini,
)
from backend.api.schemas import ChatRequest, ChatResponse, Source
from backend.session.firebase_session import (
    append_message,
    create_or_update_thread,
    get_history,
    save_trace,
    get_or_create_preferences,
)

logger = logging.getLogger(__name__)


_CHAT_TRANSLATIONS = {
    "en": {
        "no_memory_info": "I don't have any relevant information from our conversation. You can ask me about MOSDAC satellite data, or tell me to remember something.",
        "unknown_chat": "I'm not sure how to respond to that. I can help with MOSDAC satellite data questions, or you can ask me to remember something.",
        "kg_no_results": "I couldn't find relevant information for your question in the knowledge graph. Please try rephrasing or ask about a specific satellite or product.",
        "no_results": "I couldn't find relevant information. Please try rephrasing.",
        "unexpected_error": "An unexpected error occurred. Please try again later.",
        "kg_no_info": "I found related information but could not form a clear answer."
    },
    "hi": {
        "no_memory_info": "हमारी बातचीत से मेरे पास कोई प्रासंगिक जानकारी नहीं है। आप मुझसे MOSDAC उपग्रह डेटा के बारे में पूछ सकते हैं, या मुझे कुछ याद रखने के लिए कह सकते हैं।",
        "unknown_chat": "मुझे यकीन नहीं है कि इसका क्या जवाब दूँ। मैं MOSDAC उपग्रह डेटा प्रश्नों में मदद कर सकता हूँ, या आप मुझे कुछ याद रखने के लिए कह सकते हैं।",
        "kg_no_results": "मुझे ज्ञान ग्राफ़ (Knowledge Graph) में आपके प्रश्न के लिए प्रासंगिक जानकारी नहीं मिली। कृपया दूसरे शब्दों में प्रयास करें या किसी विशिष्ट उपग्रह या उत्पाद के बारे में पूछें।",
        "no_results": "मुझे प्रासंगिक जानकारी नहीं मिल सकी। कृपया किसी अन्य तरीके से पूछने का प्रयास करें।",
        "unexpected_error": "एक अप्रत्याशित त्रुटि हुई। कृपया बाद में पुनः प्रयास करें।",
        "kg_no_info": "मुझे संबंधित जानकारी मिली लेकिन स्पष्ट उत्तर नहीं बन सका।"
    }
}


def _sources_json(sources: List[Source]) -> str:
    try:
        return json.dumps([s.model_dump() for s in sources])
    except Exception:
        return "[]"


def _persist_exchange(
    user_id: str,
    thread_id: str,
    user_message: str,
    response: ChatResponse,
) -> None:
    """Persist the assistant reply (with sources/mode) and thread metadata."""
    append_message(
        user_id,
        thread_id,
        "assistant",
        response.answer,
        sources_json=_sources_json(response.sources),
        mode=response.mode.value,
    )
    create_or_update_thread(user_id, thread_id, user_message, response.answer, increment_by=2)


def save_trace_best_effort(start_time, user_id, query, mode, cache_hit) -> None:
    try:
        latency_ms = (time.time() - start_time) * 1000
        save_trace(str(uuid.uuid4()), user_id, query, mode, latency_ms, cache_hit)
    except Exception as e:
        logger.debug("Trace save failed: %s", e)


def try_kg(user_id: str, thread_id: str, message: str) -> Tuple[Optional[dict], str, Optional[str], int, int]:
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


def fuse_results(
    mode: Mode,
    kg_result,
    rag_result,
    kg_status,
    kg_error,
    kg_records_count,
    kg_filtered_count,
    gemini_used,
    locale: str = "en",
) -> ChatResponse:
    t = _CHAT_TRANSLATIONS.get(locale, _CHAT_TRANSLATIONS["en"])
    if mode == Mode.KG and kg_result and kg_records_count > 0:
        answer = kg_result.get("answer") or t["kg_no_info"]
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
        answer = t["no_results"]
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
        final_answer = t["no_results"]
        kg_error = kg_error or "no_results"

    final_mode = Mode.BOTH if (kg_records_count > 0 and rag_result) else (Mode.KG if kg_records_count > 0 else (Mode.RAG if rag_result else mode))
    combined_error = kg_error if kg_error else rag_error

    return ChatResponse(
        answer=final_answer, sources=kg_sources_list + rag_sources_list,
        mode=final_mode, error=combined_error, gemini_used=gemini_used, cache_hit=False,
        kg_status=kg_status, kg_records_count=kg_records_count, kg_filtered_count=kg_filtered_count,
    )


def handle_chat(user_id: str, payload: ChatRequest) -> ChatResponse:
    """Full chat flow. Always returns a ChatResponse carrying the thread_id."""
    start_time = time.time()
    locale = payload.locale if payload.locale in ("en", "hi") else "en"
    t = _CHAT_TRANSLATIONS.get(locale, _CHAT_TRANSLATIONS["en"])

    thread_id = payload.thread_id or f"thread_{uuid.uuid4().hex[:12]}"
    mode = decide_mode(payload.message)

    if mode == Mode.CHAT:
        append_message(user_id, thread_id, "user", payload.message)

        glossary_match = lookup_glossary(payload.message)
        if glossary_match:
            term, glossary_answer = glossary_match
            cache_key_msg = f"glossary:{term}"
            cached = get_cached_answer(cache_key_msg, "glossary")
            if cached:
                response = ChatResponse(
                    answer=cached["answer"], sources=[], mode=Mode.CHAT, thread_id=thread_id,
                    gemini_used=False, cache_hit=True,
                    kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
                )
                _persist_exchange(user_id, thread_id, payload.message, response)
                save_trace_best_effort(start_time, user_id, payload.message, "glossary", True)
                return response
            response = ChatResponse(
                answer=glossary_answer, sources=[], mode=Mode.CHAT, thread_id=thread_id,
                gemini_used=False, cache_hit=False,
                kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
            )
            _persist_exchange(user_id, thread_id, payload.message, response)
            set_cached_answer(cache_key_msg, "glossary", {"answer": glossary_answer})
            save_trace_best_effort(start_time, user_id, payload.message, "glossary", False)
            return response

        if is_greeting(payload.message):
            answer = handle_greeting(payload.message, locale=locale)
        elif is_memory_write(payload.message):
            answer = handle_memory_write(payload.message, locale=locale)
        elif is_memory_recall(payload.message):
            stored_history = get_history(user_id, thread_id)
            answer = handle_memory_recall(payload.message, stored_history, locale=locale) or t["no_memory_info"]
        else:
            answer = t["unknown_chat"]

        response = ChatResponse(
            answer=answer, sources=[], mode=mode, thread_id=thread_id,
            gemini_used=False, cache_hit=False,
            kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
        )
        _persist_exchange(user_id, thread_id, payload.message, response)
        save_trace_best_effort(start_time, user_id, payload.message, mode.value, False)
        return response

    glossary_match = lookup_glossary(payload.message)
    if glossary_match:
        term, glossary_answer = glossary_match
        cache_key_msg = f"glossary:{term}"
        cached = get_cached_answer(cache_key_msg, "glossary")
        if cached:
            append_message(user_id, thread_id, "user", payload.message)
            response = ChatResponse(
                answer=cached["answer"], sources=[], mode=Mode.CHAT, thread_id=thread_id,
                gemini_used=False, cache_hit=True,
                kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
            )
            _persist_exchange(user_id, thread_id, payload.message, response)
            save_trace_best_effort(start_time, user_id, payload.message, "glossary", True)
            return response

        append_message(user_id, thread_id, "user", payload.message)
        response = ChatResponse(
            answer=glossary_answer, sources=[], mode=Mode.CHAT, thread_id=thread_id,
            gemini_used=False, cache_hit=False,
            kg_status="disabled", kg_records_count=0, kg_filtered_count=0,
        )
        _persist_exchange(user_id, thread_id, payload.message, response)
        set_cached_answer(cache_key_msg, "glossary", {"answer": glossary_answer})
        save_trace_best_effort(start_time, user_id, payload.message, "glossary", False)
        return response

    if mode == Mode.KG:
        append_message(user_id, thread_id, "user", payload.message)
        kg_result, kg_status, kg_error, kg_records_count, kg_filtered_count = try_kg(user_id, thread_id, payload.message)

        if kg_result and kg_records_count > 0 and kg_result.get("answer"):
            response = ChatResponse(
                answer=kg_result["answer"],
                sources=[Source(source="Knowledge Graph", content_preview=f"Filtered results: {kg_filtered_count} records.", cypher=kg_result.get("cypher"), rows=kg_filtered_count)],
                mode=Mode.KG, thread_id=thread_id, gemini_used=False, cache_hit=False,
                kg_status=kg_status, kg_records_count=kg_records_count, kg_filtered_count=kg_filtered_count,
            )
            _persist_exchange(user_id, thread_id, payload.message, response)
            save_trace_best_effort(start_time, user_id, payload.message, mode.value, False)
            return response

        if not needs_gemini(payload.message):
            response = ChatResponse(
                answer=t["kg_no_results"],
                sources=[], mode=Mode.KG, thread_id=thread_id,
                error=kg_error or "no_results", gemini_used=False, cache_hit=False,
                kg_status=kg_status, kg_records_count=0, kg_filtered_count=0,
            )
            _persist_exchange(user_id, thread_id, payload.message, response)
            save_trace_best_effort(start_time, user_id, payload.message, mode.value, False)
            return response

    cached = get_cached_answer(payload.message, mode.value)
    if cached:
        append_message(user_id, thread_id, "user", payload.message)
        response = ChatResponse(
            answer=cached["answer"],
            sources=[Source(**s) if isinstance(s, dict) else s for s in cached.get("sources", [])],
            mode=Mode(cached.get("mode", mode.value)), thread_id=thread_id,
            error=cached.get("error"), gemini_used=True, cache_hit=True,
            kg_status=cached.get("kg_status"),
            kg_records_count=cached.get("kg_records_count"),
            kg_filtered_count=cached.get("kg_filtered_count"),
        )
        _persist_exchange(user_id, thread_id, payload.message, response)
        save_trace_best_effort(start_time, user_id, payload.message, mode.value, True)
        return response

    if mode != Mode.KG:
        append_message(user_id, thread_id, "user", payload.message)
    stored_history = get_history(user_id, thread_id)

    kg_result = None
    rag_result = None
    kg_status = "disabled"
    kg_error = None
    kg_records_count = 0
    kg_filtered_count = 0

    if mode in (Mode.KG, Mode.BOTH):
        kg_result, kg_status, kg_error, kg_records_count, kg_filtered_count = try_kg(user_id, thread_id, payload.message)

    gemini_used = False
    if mode in (Mode.RAG, Mode.BOTH):
        try:
            from rag_pipeline.retrieve import run_rag_pipeline

            prefs = get_or_create_preferences(user_id)
            rag_history = stored_history if is_domain_followup(payload.message, stored_history) else None
            rag_result = run_rag_pipeline(payload.message, history=rag_history, preferences=prefs, locale=locale)
            gemini_used = rag_result.get("error") != "gemini_quota_exhausted"
        except Exception as e:
            logger.error("RAG pipeline failed: %s", e)
            rag_result = {"answer": t["unexpected_error"], "sources": [], "error": "rag_pipeline_error"}

    response = fuse_results(mode, kg_result, rag_result, kg_status, kg_error, kg_records_count, kg_filtered_count, gemini_used, locale=locale)
    response.thread_id = thread_id

    _persist_exchange(user_id, thread_id, payload.message, response)

    all_sources = [s.model_dump() for s in response.sources]
    set_cached_answer(payload.message, mode.value, {
        "answer": response.answer, "sources": all_sources,
        "mode": response.mode.value, "error": response.error,
        "kg_status": response.kg_status, "kg_records_count": response.kg_records_count,
        "kg_filtered_count": response.kg_filtered_count,
    })

    save_trace_best_effort(start_time, user_id, payload.message, response.mode.value, False)
    return response
