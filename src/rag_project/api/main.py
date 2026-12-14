"""FastAPI application entry point.

Run locally:
    uv run uvicorn rag_project.api.main:app --reload --port 8000
or:
    uv run rag-api
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import Settings, get_settings
from ..db.session import init_db, make_session_factory
from ..services.chat_service import ChatService
from ..services.rate_limit import RateLimiter
from .auth import TokenVerifier
from .routers import chats as chats_router_module
from .routers import health as health_router_module

logger = logging.getLogger(__name__)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or get_settings()
    session_factory, db_engine = make_session_factory(settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await init_db(app.state.db_engine)
        yield
        await app.state.db_engine.dispose()

    app = FastAPI(title="LLM/NLP RAG Chatbot API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.db_engine = db_engine
    app.state.chat_service = ChatService(settings)
    app.state.rate_limiter = RateLimiter()
    app.state.token_verifier = TokenVerifier(
        jwks_url=settings.clerk_jwks_url,
        issuer=settings.clerk_issuer,
        audience=settings.clerk_audience,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    app.include_router(health_router_module.router)
    app.include_router(chats_router_module.router)
    app.include_router(chats_router_module.guest_router)

    @app.get("/", tags=["root"])
    async def root() -> dict:
        return {"name": "LLM/NLP RAG Chatbot API", "docs": "/docs", "health": "/health"}

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "rag_project.api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    run()
