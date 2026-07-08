"""
backend/api/deps.py
Shared FastAPI dependencies.
"""

from fastapi import Depends, Response

from backend.auth.firebase_auth import get_current_user
from backend.rate_limit import check_rate_limit, get_rate_limit_headers


async def rate_limited_user(
    response: Response,
    user_id: str = Depends(get_current_user),
) -> str:
    """Authenticated user with per-user rate limiting and X-RateLimit-* headers."""
    check_rate_limit(user_id)
    for header, value in get_rate_limit_headers(user_id).items():
        response.headers[header] = value
    return user_id
