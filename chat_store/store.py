"""In-memory chat store with JSON file persistence."""

from __future__ import annotations

from datetime import datetime
import logging
from typing import List, Optional

from shared.json_store import JsonFileStore

from .models import ChatMessage, ChatSession, DEFAULT_CHAT_TITLE

logger = logging.getLogger(__name__)


class ChatStore(JsonFileStore[ChatSession]):
    """In-memory chat store backed by a JSON file on disk."""

    model = ChatSession
    entity_name = "chat sessions"

    def create_session(self, title: str = DEFAULT_CHAT_TITLE) -> ChatSession:
        session = ChatSession(title=title)
        self._items[session.id] = session
        self._save()
        return session

    def get_session(self, session_id: str) -> Optional[ChatSession]:
        return self.get_by_id(session_id)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        usage: Optional[dict] = None,
        event_ids: Optional[List[str]] = None,
    ) -> Optional[ChatSession]:
        session = self.get_by_id(session_id)
        if session is None:
            return None
        message = ChatMessage(
            role=role,
            content=content,
            usage=usage,
            event_ids=list(dict.fromkeys(event_ids or [])),
        )
        session.messages.append(message)
        session.updated_at = datetime.now()
        # Auto-title from first user message
        if role == "user" and session.title == DEFAULT_CHAT_TITLE and len(session.messages) == 1:
            session.title = content[:50] + ("..." if len(content) > 50 else "")
        self._save()
        return session

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._items:
            del self._items[session_id]
            self._save()
            return True
        return False
