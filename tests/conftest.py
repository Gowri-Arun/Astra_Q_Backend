"""
Shared fixtures: environment isolation, an in-memory Firestore fake, and a
TestClient with auth overridden. No real Firebase/Neo4j/Gemini calls are made.
"""

import os

# Must be set BEFORE backend.main is imported (load_dotenv won't override these).
os.environ["AUTH_REQUIRED"] = "true"
os.environ["ENABLE_KG"] = "true"
os.environ["ENABLE_ANSWER_CACHE"] = "false"
os.environ["CHAT_RATE_LIMIT_PER_MINUTE"] = "1000"
os.environ["RAG_WARMUP"] = "false"
os.environ["LOG_FORMAT"] = "text"

import pytest
from fastapi.testclient import TestClient

from backend.auth.firebase_auth import get_current_user
from backend.main import app

TEST_USER = "test-user"


class FakeFirestore:
    """In-memory stand-in for backend.session.firebase_session functions."""

    def __init__(self):
        self.threads = {}   # (user_id, thread_id) -> thread dict
        self.messages = {}  # (user_id, thread_id) -> list[dict]
        self.prefs = {}     # user_id -> dict
        self.feedback = []
        self.traces = []
        self.shares = {}    # token -> dict
        self._msg_counter = 0

    # --- messages ---
    def append_message(self, user_id, thread_id, role, content, sources_json="[]", mode=""):
        self._msg_counter += 1
        self.messages.setdefault((user_id, thread_id), []).append({
            "id": str(self._msg_counter),
            "role": role,
            "content": content,
            "timestamp": self._msg_counter,
            "sources_json": sources_json,
            "mode": mode,
        })

    def get_history(self, user_id, thread_id):
        return list(self.messages.get((user_id, thread_id), []))

    # --- threads ---
    def create_or_update_thread(self, user_id, thread_id, user_message, assistant_message=None, increment_by=1):
        key = (user_id, thread_id)
        last = assistant_message or user_message
        if key in self.threads:
            t = self.threads[key]
            t["last_message"] = last
            t["message_count"] += increment_by
            t["updated_at"] = self._msg_counter
        else:
            self.threads[key] = {
                "thread_id": thread_id,
                "title": (user_message or "New chat")[:50],
                "created_at": self._msg_counter,
                "updated_at": self._msg_counter,
                "last_message": last,
                "message_count": increment_by,
                "is_favorite": False,
                "share_token": None,
            }

    def list_threads(self, user_id):
        return [dict(t) for (uid, _), t in self.threads.items() if uid == user_id]

    def delete_thread(self, user_id, thread_id):
        key = (user_id, thread_id)
        if key not in self.threads:
            return False
        del self.threads[key]
        self.messages.pop(key, None)
        return True

    def toggle_favorite(self, user_id, thread_id):
        key = (user_id, thread_id)
        if key not in self.threads:
            return None
        self.threads[key]["is_favorite"] = not self.threads[key]["is_favorite"]
        return self.threads[key]["is_favorite"]

    def list_favorites(self, user_id):
        return [dict(t) for (uid, _), t in self.threads.items() if uid == user_id and t["is_favorite"]]

    # --- prefs / feedback / search / traces ---
    def get_or_create_preferences(self, user_id):
        return self.prefs.setdefault(user_id, {"theme": "dark", "language": "en", "display_name": ""})

    def update_preferences(self, user_id, updates):
        prefs = self.get_or_create_preferences(user_id)
        prefs.update({k: v for k, v in updates.items() if k in {"theme", "language", "display_name"}})
        return prefs

    def submit_feedback(self, user_id, rating, text, thread_id=None):
        self.feedback.append({"user_id": user_id, "rating": rating, "text": text, "thread_id": thread_id})

    def search_messages(self, user_id, query):
        results = []
        for (uid, tid), msgs in self.messages.items():
            if uid != user_id:
                continue
            for m in msgs:
                if query.lower() in m["content"].lower():
                    results.append({
                        "thread_id": tid,
                        "thread_title": self.threads.get((uid, tid), {}).get("title", ""),
                        "role": m["role"],
                        "content": m["content"],
                        "timestamp": str(m["timestamp"]),
                    })
        return results[:50]

    def save_trace(self, trace_id, user_id, query, mode, latency_ms, cache_hit=False):
        self.traces.append({"trace_id": trace_id, "mode": mode, "cache_hit": cache_hit})

    # --- shares ---
    def create_share(self, user_id, thread_id):
        key = (user_id, thread_id)
        if key not in self.threads:
            return None
        existing = self.threads[key].get("share_token")
        if existing and existing in self.shares:
            return existing
        token = f"tok_{user_id}_{thread_id}"
        self.shares[token] = {"user_id": user_id, "thread_id": thread_id, "title": self.threads[key]["title"]}
        self.threads[key]["share_token"] = token
        return token

    def revoke_share(self, user_id, thread_id):
        key = (user_id, thread_id)
        if key not in self.threads:
            return False
        token = self.threads[key].get("share_token")
        if not token:
            return False
        self.shares.pop(token, None)
        self.threads[key]["share_token"] = None
        return True

    def get_shared_thread(self, token):
        share = self.shares.get(token)
        if not share:
            return None
        msgs = self.messages.get((share["user_id"], share["thread_id"]), [])
        return {
            "title": share["title"],
            "created_at": None,
            "messages": [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "timestamp": m["timestamp"],
                    "sources_json": m.get("sources_json", "[]"),
                    "mode": m.get("mode", ""),
                }
                for m in msgs
            ],
        }


# Consumer modules that imported firebase_session functions by name.
_PATCH_TARGETS = {
    "backend.services.chat_service": [
        "append_message", "get_history", "create_or_update_thread", "save_trace",
        "get_or_create_preferences",
    ],
    "backend.api.routes.threads": [
        "get_history", "list_threads", "delete_thread", "toggle_favorite", "list_favorites",
    ],
    "backend.api.routes.user": [
        "get_or_create_preferences", "update_preferences", "submit_feedback",
    ],
    "backend.api.routes.search": ["search_messages"],
    "backend.api.routes.share": ["create_share", "revoke_share", "get_shared_thread"],
}


@pytest.fixture
def fake_store(monkeypatch):
    import importlib

    store = FakeFirestore()
    for module_name, fn_names in _PATCH_TARGETS.items():
        module = importlib.import_module(module_name)
        for fn in fn_names:
            monkeypatch.setattr(module, fn, getattr(store, fn))
    return store


@pytest.fixture
def client(fake_store):
    app.dependency_overrides[get_current_user] = lambda: TEST_USER
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def anon_client():
    """Client with real auth dependency (no override) for 401 tests."""
    app.dependency_overrides.clear()
    with TestClient(app) as c:
        yield c
