import kg_pipeline.kg_nl_demo as kg_module
import rag_pipeline.retrieve as rag_module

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
