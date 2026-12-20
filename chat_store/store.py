"""In-memory chat store with JSON file persistence."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .models import ChatMessage, ChatSession

logger = logging.getLogger(__name__)


class ChatStore:
    """In-memory chat store backed by a JSON file on disk."""

    def __init__(self, data_path: str = "chats_data.json") -> None:
        self._sessions: Dict[str, ChatSession] = {}
        self._data_path = Path(data_path)
        self._load()

    def _load(self) -> None:
        if not self._data_path.exists():
            logger.info("No existing chats file, starting empty.")
            return
        try:
            text = self._data_path.read_text(encoding="utf-8")
            data = json.loads(text)
            for item in data:
                session = ChatSession.from_dict(item)
                self._sessions[session.id] = session
            logger.info("Loaded %d chat sessions from %s", len(self._sessions), self._data_path)
        except Exception:
            logger.exception("Failed to load chats file, starting empty.")
            self._sessions = {}

    def _save(self) -> None:
        data = [s.to_dict() for s in self._sessions.values()]
        self._data_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def create_session(self, title: str = "Новый чат") -> ChatSession:
        session = ChatSession(title=title)
        self._sessions[session.id] = session
        self._save()
        return session

    def get_session(self, session_id: str) -> Optional[ChatSession]:
        return self._sessions.get(session_id)

    def get_all(self) -> List[ChatSession]:
        return list(self._sessions.values())

    def add_message(self, session_id: str, role: str, content: str) -> Optional[ChatSession]:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        msg = ChatMessage(role=role, content=content)
        session.messages.append(msg)
        session.updated_at = datetime.now()
        # Auto-title from first user message
        if role == "user" and session.title == "Новый чат" and len(session.messages) == 1:
            session.title = content[:50] + ("..." if len(content) > 50 else "")
        self._save()
        return session

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            self._save()
            return True
        return False

    def count(self) -> int:
        return len(self._sessions)
