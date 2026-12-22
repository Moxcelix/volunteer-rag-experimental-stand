"""Pydantic models for chat sessions and messages."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

DEFAULT_CHAT_TITLE = "Новый чат"


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    usage: Optional[dict] = None  # token usage of the request that produced the message
    event_ids: List[str] = Field(default_factory=list)  # events recommended by RAG answer

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> ChatMessage:
        return cls.model_validate(dict(data))


class ChatSession(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field(default=DEFAULT_CHAT_TITLE, min_length=1, max_length=200)
    messages: List[ChatMessage] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> ChatSession:
        return cls.model_validate(dict(data))
