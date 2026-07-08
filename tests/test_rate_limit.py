import time

import pytest
from fastapi import HTTPException

from backend.rate_limit import InMemoryRateLimiter, check_rate_limit, get_rate_limit_headers


def test_allows_up_to_limit(monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "3")
    limiter = InMemoryRateLimiter()
    assert limiter.is_allowed("u1")
    assert limiter.is_allowed("u1")
    assert limiter.is_allowed("u1")
    assert not limiter.is_allowed("u1")


def test_keys_are_independent(monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "1")
    limiter = InMemoryRateLimiter()
    assert limiter.is_allowed("u1")
    assert limiter.is_allowed("u2")
    assert not limiter.is_allowed("u1")


def test_window_eviction(monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "1")
    limiter = InMemoryRateLimiter()

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    assert limiter.is_allowed("u1")
    assert not limiter.is_allowed("u1")

    # Advance past the 60s window
    monkeypatch.setattr(time, "time", lambda: now + 61)
    assert limiter.is_allowed("u1")


def test_check_rate_limit_raises_429_with_headers(monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "1")
    key = "unique-user-for-429-test"
    check_rate_limit(key)
    with pytest.raises(HTTPException) as exc_info:
        check_rate_limit(key)
    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["Retry-After"] == "60"
    assert exc_info.value.headers["X-RateLimit-Remaining"] == "0"


def test_headers_report_remaining(monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "5")
    key = "unique-user-for-header-test"
    check_rate_limit(key)
    headers = get_rate_limit_headers(key)
    assert headers["X-RateLimit-Limit"] == "5"
    assert headers["X-RateLimit-Remaining"] == "4"
