"""Shared FastAPI dependencies."""

from fastapi import HTTPException, Request, status

from ..services.chat_service import ChatService


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def client_key(request: Request) -> str:
    settings = request.app.state.settings
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(request: Request, key: str, limit_per_minute: int) -> None:
    limiter = request.app.state.rate_limiter
    if not limiter.allow(key, limit_per_minute):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please wait a minute and try again.",
            headers={"Retry-After": "60"},
        )
