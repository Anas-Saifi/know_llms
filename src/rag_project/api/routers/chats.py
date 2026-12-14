"""Chat endpoints.

Two flows share the same graph service and SSE protocol:

- **Guest** (unauthenticated, stateless): the client sends the transcript;
  the backend runs the graph and streams, storing nothing.
- **Saved** (Clerk-authenticated): chats/messages persist per user; the
  backend loads history from the DB and saves each exchange. A guest
  transcript can be claimed after sign-up via ``POST /chats/import``.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ...db.models import Chat, Message
from ...db.session import get_db
from ...services.chat_service import ChatService, sse
from ..auth import get_current_user_id
from ..deps import client_key, enforce_rate_limit, get_chat_service
from ..schemas import (
    ChatOut,
    CreateChatRequest,
    GuestChatRequest,
    ImportChatRequest,
    MessageOut,
    SavedChatStreamRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/chats", tags=["chats"])
guest_router = APIRouter(prefix="/api/v1/guest", tags=["guest"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _title_from(text: str, fallback: str = "New chat") -> str:
    collapsed = " ".join(text.split()).strip()
    return collapsed[:120] if collapsed else fallback


def _chat_out(chat: Chat, message_count: Optional[int] = None) -> ChatOut:
    return ChatOut(
        id=str(chat.id),
        title=chat.title,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
        message_count=message_count,
    )


def _message_out(message: Message) -> MessageOut:
    return MessageOut(
        id=str(message.id),
        chat_id=str(message.chat_id),
        role=message.role,
        content=message.content,
        citations=message.citations or [],
        created_at=message.created_at,
    )


async def _get_owned_chat(db: AsyncSession, user_id: str, chat_id: str) -> Chat:
    try:
        parsed = uuid.UUID(chat_id)
    except (ValueError, TypeError):
        raise HTTPException(status_code=404, detail="Chat not found")
    result = await db.execute(
        select(Chat).where(Chat.id == parsed, Chat.user_id == user_id)
    )
    chat = result.scalar_one_or_none()
    if chat is None:  # also covers "belongs to another user" -> don't leak existence
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


async def _persist_assistant(session_factory, chat_id, content: str, citations: list) -> None:
    async with session_factory() as db:
        chat = await db.get(Chat, chat_id)
        if chat is None:
            return
        db.add(
            Message(
                chat_id=chat.id,
                role="assistant",
                content=content,
                citations=citations or [],
            )
        )
        chat.updated_at = _now()
        await db.commit()


# --------------------------------------------------------------------------- #
# Guest flow (no persistence)
# --------------------------------------------------------------------------- #


@guest_router.post("/chat/stream")
async def guest_chat_stream(
    payload: GuestChatRequest,
    request: Request,
    service: ChatService = Depends(get_chat_service),
):
    settings = request.app.state.settings
    enforce_rate_limit(
        request,
        f"guest:{client_key(request)}",
        settings.guest_rate_limit_per_minute,
    )
    messages = payload.messages[-settings.history_limit :]
    history = [
        {"role": m.role, "content": m.content} for m in messages[:-1]
    ]
    latest = messages[-1].content

    async def gen():
        async for event, data in service.stream_chat(history, latest):
            yield sse(event, data)

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


# --------------------------------------------------------------------------- #
# Saved-chat CRUD (authenticated)
# --------------------------------------------------------------------------- #


@router.post("", response_model=ChatOut, status_code=status.HTTP_201_CREATED)
async def create_chat(
    payload: Optional[CreateChatRequest] = None,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    chat = Chat(
        user_id=user_id,
        title=_title_from(payload.title) if payload and payload.title else "New chat",
    )
    db.add(chat)
    await db.commit()
    await db.refresh(chat)
    return _chat_out(chat, message_count=0)


@router.get("", response_model=List[ChatOut])
async def list_chats(
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Chat, func.count(Message.id))
        .outerjoin(Message, Message.chat_id == Chat.id)
        .where(Chat.user_id == user_id)
        .group_by(Chat.id)
        .order_by(Chat.updated_at.desc())
    )
    return [_chat_out(chat, count) for chat, count in result.all()]


@router.post("/import", response_model=ChatOut, status_code=status.HTTP_201_CREATED)
async def import_chat(
    payload: ImportChatRequest,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    """Claim an anonymous guest transcript into the caller's saved chats."""
    first_user = next((m.content for m in payload.messages if m.role == "user"), "")
    title = _title_from(payload.title) if payload.title else _title_from(first_user)
    chat = Chat(user_id=user_id, title=title)
    db.add(chat)
    await db.flush()  # assign chat.id
    base = _now()
    for i, m in enumerate(payload.messages):
        db.add(
            Message(
                chat_id=chat.id,
                role=m.role,
                content=m.content,
                citations=[c.model_dump() for c in m.citations]
                if m.role == "assistant"
                else [],
                created_at=base + timedelta(milliseconds=i),
            )
        )
    chat.updated_at = base + timedelta(milliseconds=len(payload.messages))
    await db.commit()
    await db.refresh(chat)
    return _chat_out(chat, message_count=len(payload.messages))


@router.get("/{chat_id}/messages", response_model=List[MessageOut])
async def get_messages(
    chat_id: str,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    chat = await _get_owned_chat(db, user_id, chat_id)
    result = await db.execute(
        select(Message)
        .where(Message.chat_id == chat.id)
        .order_by(Message.created_at.asc())
    )
    return [_message_out(m) for m in result.scalars().all()]


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(
    chat_id: str,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    chat = await _get_owned_chat(db, user_id, chat_id)
    await db.delete(chat)
    await db.commit()
    return None


# --------------------------------------------------------------------------- #
# Saved-chat streaming (authenticated)
# --------------------------------------------------------------------------- #


@router.post("/{chat_id}/messages/stream")
async def saved_chat_stream(
    chat_id: str,
    payload: SavedChatStreamRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    service: ChatService = Depends(get_chat_service),
):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    enforce_rate_limit(
        request, f"user:{user_id}", settings.auth_rate_limit_per_minute
    )

    # Load ownership + history, then persist the user message before streaming.
    async with session_factory() as db:
        chat = await _get_owned_chat(db, user_id, chat_id)
        result = await db.execute(
            select(Message)
            .where(Message.chat_id == chat.id)
            .order_by(Message.created_at.asc())
        )
        history_rows = result.scalars().all()[-settings.history_limit :]
        history = [{"role": m.role, "content": m.content} for m in history_rows]

        db.add(
            Message(
                chat_id=chat.id,
                role="user",
                content=payload.content,
                citations=[],
            )
        )
        if chat.title == "New chat":
            chat.title = _title_from(payload.content)
        chat.updated_at = _now()
        await db.commit()
        chat_uuid = chat.id

    async def gen():
        accumulated = ""
        citations: list = []
        persisted = False
        try:
            async for event, data in service.stream_chat(history, payload.content):
                if event == "token":
                    accumulated += data.get("delta", "")
                elif event == "citations":
                    citations = data.get("citations") or []
                elif event == "done":
                    content = data.get("response") or accumulated
                    citations = data.get("citations") or citations
                    await _persist_assistant(
                        session_factory, chat_uuid, content, citations
                    )
                    persisted = True
                    yield sse(event, data)
                    return
                elif event == "error" and accumulated.strip() and not persisted:
                    await _persist_assistant(
                        session_factory, chat_uuid, accumulated.strip(), citations
                    )
                    persisted = True
                yield sse(event, data)
            if not persisted and accumulated.strip():
                await _persist_assistant(
                    session_factory, chat_uuid, accumulated.strip(), citations
                )
        except asyncio.CancelledError:
            if accumulated.strip() and not persisted:
                try:
                    await asyncio.shield(
                        _persist_assistant(
                            session_factory, chat_uuid, accumulated.strip(), citations
                        )
                    )
                except Exception:
                    logger.warning("could not persist partial assistant message", exc_info=True)
            raise

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)
