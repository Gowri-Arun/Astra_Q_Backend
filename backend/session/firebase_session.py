import os
import json
import base64
import logging
from typing import List, Dict, Optional

import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore import Client, Query, Increment, SERVER_TIMESTAMP

logger = logging.getLogger(__name__)

_db: Optional[Client] = None

THREAD_COLLECTION = "threads"


def _load_firebase_credentials() -> credentials.Certificate:
    b64_env = os.getenv("FIREBASE_SERVICE_ACCOUNT_B64")
    if b64_env:
        try:
            decoded = base64.b64decode(b64_env)
            service_account_info = json.loads(decoded)
            logger.info("Firebase credentials loaded from FIREBASE_SERVICE_ACCOUNT_B64")
            return credentials.Certificate(service_account_info)
        except Exception as e:
            raise RuntimeError(
                "Failed to initialize Firebase from FIREBASE_SERVICE_ACCOUNT_B64: "
                f"{type(e).__name__}. Ensure the env var contains a valid base64-encoded "
                "service account JSON."
            ) from e

    json_env = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
    if json_env:
        try:
            service_account_info = json.loads(json_env)
            logger.info("Firebase credentials loaded from FIREBASE_SERVICE_ACCOUNT_JSON")
            return credentials.Certificate(service_account_info)
        except Exception as e:
            raise RuntimeError(
                "Failed to initialize Firebase from FIREBASE_SERVICE_ACCOUNT_JSON: "
                f"{type(e).__name__}. Ensure the env var contains valid JSON."
            ) from e

    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if cred_path:
        if not os.path.isfile(cred_path):
            raise RuntimeError(
                f"GOOGLE_APPLICATION_CREDENTIALS file not found: {cred_path}"
            )
        try:
            logger.info("Firebase credentials loaded from file: %s", cred_path)
            return credentials.Certificate(cred_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize Firebase from {cred_path}: {type(e).__name__}"
            ) from e

    raise RuntimeError(
        "No Firebase credentials found. Set one of: "
        "FIREBASE_SERVICE_ACCOUNT_B64, FIREBASE_SERVICE_ACCOUNT_JSON, "
        "or GOOGLE_APPLICATION_CREDENTIALS."
    )


def init_firebase() -> Client:
    global _db
    if firebase_admin._apps:
        _db = firestore.client()
        return _db
    cred = _load_firebase_credentials()
    firebase_admin.initialize_app(cred)
    _db = firestore.client()
    return _db


def get_db() -> Client:
    global _db
    if _db is None:
        return init_firebase()
    return _db


# ---------------- MESSAGE HELPERS ----------------

def append_message(
    user_id: str,
    thread_id: str,
    role: str,
    content: str,
    sources_json: str = "[]",
    mode: str = "",
) -> None:
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
        .collection("messages")
    )
    col_ref.add({
        "role": role,
        "content": content,
        "timestamp": SERVER_TIMESTAMP,
        "sources_json": sources_json,
        "mode": mode,
    })


def get_history(user_id: str, thread_id: str) -> List[Dict]:
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
        .collection("messages")
    )
    docs = col_ref.order_by("timestamp").stream()
    history: List[Dict] = []
    for d in docs:
        data = d.to_dict() or {}
        history.append({
            "id": d.id,
            "role": data.get("role"),
            "content": data.get("content"),
            "timestamp": data.get("timestamp"),
            "sources_json": data.get("sources_json", "[]"),
            "mode": data.get("mode", ""),
        })
    return history


# ---------------- THREAD METADATA HELPERS ----------------

def _generate_title(content: str) -> str:
    text = (content or "").strip()
    if not text:
        return "New chat"
    if len(text) <= 50:
        return text
    trimmed = text[:50]
    last_space = trimmed.rfind(" ")
    if last_space > 20:
        return trimmed[:last_space]
    return trimmed


def create_or_update_thread(
    user_id: str,
    thread_id: str,
    user_message: str,
    assistant_message: Optional[str] = None,
    increment_by: int = 1,
) -> None:
    db = get_db()
    doc_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )
    snap = doc_ref.get()
    now = SERVER_TIMESTAMP

    if snap.exists:
        last_msg = assistant_message or user_message
        doc_ref.update({
            "last_message": last_msg,
            "updated_at": now,
            "message_count": Increment(increment_by),
        })
    else:
        title = _generate_title(user_message)
        last_msg = assistant_message or user_message
        doc_ref.set({
            "title": title,
            "created_at": now,
            "updated_at": now,
            "last_message": last_msg,
            "message_count": increment_by,
            "is_favorite": False,
        })


def list_threads(user_id: str) -> List[Dict]:
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
    )
    docs = col_ref.order_by("updated_at", direction=Query.DESCENDING).stream()
    threads: List[Dict] = []
    for d in docs:
        data = d.to_dict()
        threads.append({
            "thread_id": d.id,
            "title": data.get("title", "New chat"),
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
            "last_message": data.get("last_message", ""),
            "message_count": data.get("message_count", 0),
            "is_favorite": data.get("is_favorite", False),
        })
    return threads


def get_thread(user_id: str, thread_id: str) -> Optional[Dict]:
    db = get_db()
    doc_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )
    snap = doc_ref.get()
    if not snap.exists:
        return None
    data = snap.to_dict()
    return {
        "thread_id": snap.id,
        "title": data.get("title", "New chat"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "last_message": data.get("last_message", ""),
        "message_count": data.get("message_count", 0),
        "is_favorite": data.get("is_favorite", False),
    }


def delete_thread(user_id: str, thread_id: str) -> bool:
    db = get_db()
    doc_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )
    snap = doc_ref.get()
    if not snap.exists:
        return False
    for msg in doc_ref.collection("messages").stream():
        msg.reference.delete()
    doc_ref.delete()
    return True


def toggle_favorite(user_id: str, thread_id: str) -> Optional[bool]:
    db = get_db()
    doc_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )
    snap = doc_ref.get()
    if not snap.exists:
        return None
    current = snap.to_dict().get("is_favorite", False)
    new_val = not current
    doc_ref.update({"is_favorite": new_val})
    return new_val


def list_favorites(user_id: str) -> List[Dict]:
    db = get_db()
    col_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
    )
    docs = (
        col_ref.where("is_favorite", "==", True)
        .stream()
    )
    threads: List[Dict] = []
    for d in docs:
        data = d.to_dict()
        threads.append({
            "thread_id": d.id,
            "title": data.get("title", "New chat"),
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
            "last_message": data.get("last_message", ""),
            "message_count": data.get("message_count", 0),
            "is_favorite": True,
        })

    def get_sort_key(t):
        val = t.get("updated_at")
        if val is None:
            return 0.0
        if hasattr(val, "timestamp"):
            try:
                return val.timestamp()
            except Exception:
                pass
        if isinstance(val, (int, float)):
            return float(val)
        return 0.0

    threads.sort(key=get_sort_key, reverse=True)
    return threads



def get_or_create_preferences(user_id: str) -> Dict:
    db = get_db()
    doc_ref = db.collection("users").document(user_id)
    snap = doc_ref.get()
    defaults = {
        "display_name": "",
        "voice_responses": False,
        "system_persona": "standard",
        "llm_temperature": 0.2,
    }
    if snap.exists:
        data = snap.to_dict()
        return {
            "display_name": data.get("display_name", ""),
            "voice_responses": bool(data.get("voice_responses", False)),
            "system_persona": data.get("system_persona", "standard"),
            "llm_temperature": float(data.get("llm_temperature", 0.2)),
        }
    doc_ref.set(defaults, merge=True)
    return defaults


def update_preferences(user_id: str, prefs: Dict) -> Dict:
    db = get_db()
    doc_ref = db.collection("users").document(user_id)
    allowed = {"display_name", "voice_responses", "system_persona", "llm_temperature"}
    updates = {k: v for k, v in prefs.items() if k in allowed}
    if updates:
        doc_ref.set(updates, merge=True)
    return get_or_create_preferences(user_id)


def submit_feedback(user_id: str, rating: int, text: str, thread_id: Optional[str] = None) -> None:
    db = get_db()
    db.collection("feedback").add({
        "user_id": user_id,
        "rating": rating,
        "text": text,
        "thread_id": thread_id or "",
        "timestamp": SERVER_TIMESTAMP,
    })


def search_messages(user_id: str, query: str) -> List[Dict]:
    db = get_db()
    threads_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
    )
    results = []
    query_lower = query.lower()
    for t in threads_ref.stream():
        t_data = t.to_dict()
        for m in t.reference.collection("messages").order_by("timestamp").stream():
            m_data = m.to_dict()
            content = m_data.get("content", "")
            if query_lower in content.lower():
                results.append({
                    "thread_id": t.id,
                    "thread_title": t_data.get("title", ""),
                    "role": m_data.get("role", ""),
                    "content": content,
                    "timestamp": str(m_data.get("timestamp", "")),
                })
                if len(results) >= 50:
                    return results
    return results


# ---------------- SHARE LINKS ----------------

SHARED_COLLECTION = "shared_threads"


def create_share(user_id: str, thread_id: str) -> Optional[str]:
    """Create (or reuse) a public share token for a thread.

    Returns the token, or None if the thread doesn't exist.
    """
    import secrets

    db = get_db()
    thread_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )
    snap = thread_ref.get()
    if not snap.exists:
        return None

    data = snap.to_dict()
    existing = data.get("share_token")
    if existing:
        # Reuse if the share doc still exists (idempotent)
        share_snap = db.collection(SHARED_COLLECTION).document(existing).get()
        if share_snap.exists:
            return existing

    token = secrets.token_urlsafe(16)
    db.collection(SHARED_COLLECTION).document(token).set({
        "user_id": user_id,
        "thread_id": thread_id,
        "title": data.get("title", "Shared chat"),
        "created_at": SERVER_TIMESTAMP,
    })
    thread_ref.update({"share_token": token})
    return token


def revoke_share(user_id: str, thread_id: str) -> bool:
    """Revoke a thread's share link. Returns True if one was revoked."""
    db = get_db()
    thread_ref = (
        db.collection("users")
        .document(user_id)
        .collection(THREAD_COLLECTION)
        .document(thread_id)
    )
    snap = thread_ref.get()
    if not snap.exists:
        return False
    token = snap.to_dict().get("share_token")
    if not token:
        return False
    db.collection(SHARED_COLLECTION).document(token).delete()
    thread_ref.update({"share_token": None})
    return True


def get_shared_thread(token: str) -> Optional[Dict]:
    """Resolve a share token to its thread content. Strips user identifiers."""
    db = get_db()
    share_snap = db.collection(SHARED_COLLECTION).document(token).get()
    if not share_snap.exists:
        return None
    share = share_snap.to_dict()
    owner_id = share.get("user_id")
    thread_id = share.get("thread_id")
    if not owner_id or not thread_id:
        return None

    messages = get_history(owner_id, thread_id)
    return {
        "title": share.get("title", "Shared chat"),
        "created_at": share.get("created_at"),
        "messages": [
            {
                "role": m["role"],
                "content": m["content"],
                "timestamp": m.get("timestamp"),
                "sources_json": m.get("sources_json", "[]"),
                "mode": m.get("mode", ""),
            }
            for m in messages
        ],
    }


def save_trace(
    trace_id: str,
    user_id: str,
    query: str,
    mode: str,
    latency_ms: float,
    cache_hit: bool = False,
) -> None:
    try:
        db = get_db()
        db.collection("traces").document(trace_id).set({
            "user_id": user_id,
            "query": query,
            "mode": mode,
            "latency_ms": latency_ms,
            "cache_hit": cache_hit,
            "timestamp": SERVER_TIMESTAMP,
        })
    except Exception as e:
        logger.warning("Failed to save trace: %s", e)
