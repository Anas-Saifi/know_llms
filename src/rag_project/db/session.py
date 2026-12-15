"""Async SQLAlchemy engine/session helpers."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from .models import Base


def _ensure_sqlite_parent(url: str) -> None:
    if url.startswith("sqlite") and ":///" in url:
        raw = url.split(":///", 1)[1]
        if raw and raw != ":memory:":
            Path(raw).parent.mkdir(parents=True, exist_ok=True)


async def init_db(engine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


def make_session_factory(url: str):
    """Return (session_factory, engine).

    The factory lazily runs ``create_all`` on first use: some serverless
    runtimes (Vercel) do not execute FastAPI lifespan startup, so tables
    must not depend on it. ``create_all`` is idempotent (checkfirst), and a
    per-process lock prevents concurrent first requests from racing it.
    """
    _ensure_sqlite_parent(url)
    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_async_engine(url, pool_pre_ping=True, **kwargs)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    state: dict = {"ready": False, "lock": None}

    @asynccontextmanager
    async def session_factory() -> AsyncIterator[AsyncSession]:
        if not state["ready"]:
            if state["lock"] is None:
                state["lock"] = asyncio.Lock()
            async with state["lock"]:
                if not state["ready"]:
                    await init_db(engine)
                    state["ready"] = True
        async with maker() as session:
            yield session

    return session_factory, engine


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        yield session
