import pytest
from fastapi import HTTPException

from backend.auth import firebase_auth
from backend.auth.firebase_auth import _extract_bearer_token, get_current_user


@pytest.mark.parametrize(
    "header",
    [None, "", "Bearer", "Bearer ", "Basic abc123", "bearer token"],
)
def test_extract_bearer_token_rejects_malformed(header):
    with pytest.raises(HTTPException) as exc_info:
        _extract_bearer_token(header)
    assert exc_info.value.status_code == 401


def test_extract_bearer_token_accepts_valid():
    assert _extract_bearer_token("Bearer abc.def.ghi") == "abc.def.ghi"


@pytest.mark.anyio
async def test_get_current_user_anonymous_when_auth_disabled(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    assert await get_current_user(None) == "anonymous"


@pytest.mark.anyio
async def test_get_current_user_requires_token_when_enabled(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    with pytest.raises(HTTPException) as exc_info:
        await get_current_user(None)
    assert exc_info.value.status_code == 401


@pytest.mark.anyio
async def test_get_current_user_returns_uid_for_valid_token(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setattr(
        firebase_auth.auth,
        "verify_id_token",
        lambda token, check_revoked: {"uid": "uid-123", "firebase": {}},
    )
    assert await get_current_user("Bearer sometoken") == "uid-123"


@pytest.mark.anyio
async def test_get_current_user_expired_token_401(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")

    def raise_expired(token, check_revoked):
        raise firebase_auth.auth.ExpiredIdTokenError("expired", None)

    monkeypatch.setattr(firebase_auth.auth, "verify_id_token", raise_expired)
    with pytest.raises(HTTPException) as exc_info:
        await get_current_user("Bearer expiredtoken")
    assert exc_info.value.status_code == 401
    assert "expired" in exc_info.value.detail.lower()


@pytest.mark.anyio
async def test_get_current_user_token_missing_uid_401(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setattr(
        firebase_auth.auth,
        "verify_id_token",
        lambda token, check_revoked: {"firebase": {}},
    )
    with pytest.raises(HTTPException) as exc_info:
        await get_current_user("Bearer sometoken")
    assert exc_info.value.status_code == 401


@pytest.fixture
def anyio_backend():
    return "asyncio"
