import kg_pipeline.kg_nl_demo as kg_module
import rag_pipeline.retrieve as rag_module

from backend.answer_cache import get_cached_answer
from backend.api.schemas import ChatRequest
from backend.services.chat_service import handle_chat
from tests.conftest import TEST_USER


def test_greeting_no_llm(client, fake_store):
    res = client.post("/api/chat", json={"message": "hello"})
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "chat"
    assert data["gemini_used"] is False
    assert data["thread_id"]
    # Both user + assistant messages persisted
    history = fake_store.get_history(TEST_USER, data["thread_id"])
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_chat_returns_provided_thread_id(client, fake_store, monkeypatch):
    monkeypatch.setattr(
        rag_module, "run_rag_pipeline",
        lambda query, history=None, **kw: {"answer": "RAG answer", "sources": []},
    )
    res = client.post("/api/chat", json={"message": "how does rainfall estimation work?", "thread_id": "mythread_1"})
    assert res.status_code == 200
    assert res.json()["thread_id"] == "mythread_1"


def test_glossary_path_no_llm(client, fake_store):
    res = client.post("/api/chat", json={"message": "what is AMV?"})
    assert res.status_code == 200
    data = res.json()
    assert data["gemini_used"] is False
    assert "wind" in data["answer"].lower()
    assert data["thread_id"]


def test_rag_path_with_mocked_pipeline(client, fake_store, monkeypatch):
    monkeypatch.setattr(
        rag_module, "run_rag_pipeline",
        lambda query, history=None, **kw: {
            "answer": "Rainfall is estimated using IR brightness temperature.",
            "sources": [{"source": "doc.json", "content_preview": "preview text"}],
        },
    )
    res = client.post("/api/chat", json={"message": "how does rainfall estimation work in detail?"})
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "rag"
    assert data["answer"].startswith("Rainfall")
    assert data["sources"][0]["source"] == "doc.json"
    # Assistant message stored with sources for history rendering
    history = fake_store.get_history(TEST_USER, data["thread_id"])
    assert "doc.json" in history[-1]["sources_json"]
    assert history[-1]["mode"] == "rag"


def test_kg_path_with_mocked_kg(client, fake_store, monkeypatch):
    monkeypatch.setattr(
        kg_module, "ask_kg",
        lambda question, history=None: {
            "answer": "INSAT-3D provides SST and rainfall products.",
            "cypher": "MATCH (s:Satellite) RETURN s",
            "rows": [{"satellite": "INSAT-3D"}],
            "status": "ok",
            "facts": ["INSAT-3D | SST"],
            "filtered_count": 1,
        },
    )
    res = client.post("/api/chat", json={"message": "which products does INSAT-3D provide?"})
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "kg"
    assert data["kg_records_count"] == 1
    assert data["sources"][0]["source"] == "Knowledge Graph"


def test_empty_message_422(client):
    res = client.post("/api/chat", json={"message": "   "})
    assert res.status_code == 422


def test_invalid_thread_id_422(client):
    res = client.post("/api/chat", json={"message": "hi", "thread_id": "bad id with spaces!"})
    assert res.status_code == 422


def test_rate_limit_429(client, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "2")
    # Fresh limiter state for this test
    from backend import rate_limit

    monkeypatch.setattr(rate_limit, "_limiter", rate_limit.InMemoryRateLimiter())

    assert client.post("/api/chat", json={"message": "hello"}).status_code == 200
    assert client.post("/api/chat", json={"message": "hello"}).status_code == 200
    res = client.post("/api/chat", json={"message": "hello"})
    assert res.status_code == 429
    assert res.headers["Retry-After"] == "60"


def test_rate_limit_headers_present(client):
    res = client.post("/api/chat", json={"message": "hello"})
    assert res.status_code == 200
    assert "X-RateLimit-Limit" in res.headers
    assert "X-RateLimit-Remaining" in res.headers


def test_rag_answers_are_not_shared_between_users_with_different_history(fake_store, monkeypatch):
    monkeypatch.setenv("ENABLE_ANSWER_CACHE", "true")
    calls = []

    def fake_rag(query, history=None, **kwargs):
        calls.append((history, kwargs))
        return {"answer": history[-2]["content"], "sources": []}

    monkeypatch.setattr(rag_module, "run_rag_pipeline", fake_rag)
    fake_store.append_message("user-a", "thread-a", "user", "INSAT-3D context")
    fake_store.append_message("user-b", "thread-b", "user", "Oceansat context")
    question = "explain rainfall retrieval"

    first = handle_chat("user-a", ChatRequest(message=question, thread_id="thread-a"))
    second = handle_chat("user-b", ChatRequest(message=question, thread_id="thread-b"))

    assert first.answer == "INSAT-3D context"
    assert second.answer == "Oceansat context"
    assert first.cache_hit is False
    assert second.cache_hit is False
    assert len(calls) == 2
    assert get_cached_answer(question, "rag") is None


def test_rag_answers_are_not_shared_across_locale_or_persona_changes(fake_store, monkeypatch):
    monkeypatch.setenv("ENABLE_ANSWER_CACHE", "true")
    calls = []

    def fake_rag(query, history=None, preferences=None, locale="en", **kwargs):
        calls.append((preferences["system_persona"], locale))
        return {"answer": f"{preferences['system_persona']}:{locale}", "sources": []}

    monkeypatch.setattr(rag_module, "run_rag_pipeline", fake_rag)
    user_id = "user-preferences"
    fake_store.prefs[user_id] = {"system_persona": "standard", "llm_temperature": 0.2}
    question = "explain rainfall retrieval"

    english = handle_chat(user_id, ChatRequest(message=question, thread_id="prefs-en", locale="en"))
    fake_store.prefs[user_id] = {"system_persona": "expert", "llm_temperature": 0.8}
    hindi = handle_chat(user_id, ChatRequest(message=question, thread_id="prefs-hi", locale="hi"))

    assert english.answer == "standard:en"
    assert hindi.answer == "expert:hi"
    assert english.cache_hit is False
    assert hindi.cache_hit is False
    assert calls == [("standard", "en"), ("expert", "hi")]
    assert get_cached_answer(question, "rag") is None


def test_stateless_glossary_responses_remain_shared_cacheable(client, monkeypatch):
    monkeypatch.setenv("ENABLE_ANSWER_CACHE", "true")

    first = client.post("/api/chat", json={"message": "what is AMV?"})
    second = client.post("/api/chat", json={"message": "what is AMV?"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is True
