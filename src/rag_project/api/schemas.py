"""Pydantic request/response schemas for the chat API."""

from datetime import datetime
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


class Citation(BaseModel):
    chunk_id: Optional[Union[int, str]] = None
    title: str = Field(default="", max_length=500)
    citation: str = Field(default="", max_length=1000)
    pages: str = Field(default="", max_length=100)
    snippet: str = Field(default="", max_length=2000)


class HistoryMessage(BaseModel):
    """A message in a client-sent transcript (guest flow / chat import)."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)
    citations: List[Citation] = Field(default_factory=list, max_length=8)


class GuestChatRequest(BaseModel):
    messages: List[HistoryMessage] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def _last_is_user(self) -> "GuestChatRequest":
        if not self.messages or self.messages[-1].role != "user":
            raise ValueError("the last message must be from the user")
        return self


class SavedChatStreamRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class CreateChatRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)


class ImportChatRequest(BaseModel):
    """Claim a guest transcript into the caller's account after sign-up."""

    title: Optional[str] = Field(default=None, max_length=120)
    messages: List[HistoryMessage] = Field(min_length=1, max_length=100)


class ChatOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: Optional[int] = None


class MessageOut(BaseModel):
    id: str
    chat_id: str
    role: str
    content: str
    citations: List[Citation] = Field(default_factory=list)
    created_at: datetime
