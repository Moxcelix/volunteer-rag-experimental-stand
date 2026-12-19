"""In-memory event store with JSON file persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from .models import Event

logger = logging.getLogger(__name__)


class EventStore:
    """In-memory store backed by a JSON file on disk."""

    def __init__(self, data_path: str = "events_data.json") -> None:
        self._events: Dict[str, Event] = {}
        self._data_path = Path(data_path)
        self._load()

    # -- persistence --------------------------------------------------------

    def _load(self) -> None:
        """Load events from JSON file on startup."""
        if not self._data_path.exists():
            logger.info("No existing events file, starting empty.")
            return
        try:
            text = self._data_path.read_text(encoding="utf-8")
            data = json.loads(text)
            for item in data:
                event = Event.from_dict(item)
                self._events[event.id] = event
            logger.info("Loaded %d events from %s", len(self._events), self._data_path)
        except Exception:
            logger.exception("Failed to load events file, starting empty.")
            self._events = {}

    def _save(self) -> None:
        """Persist all events to JSON file."""
        data = [e.to_dict() for e in self._events.values()]
        self._data_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # -- CRUD ---------------------------------------------------------------

    def create(self, event: Event) -> Event:
        """Create a new event. Returns the event with generated id."""
        self._events[event.id] = event
        self._save()
        logger.info("Created event: %s", event.id)
        return event

    def get(self, event_id: str) -> Optional[Event]:
        """Get an event by id."""
        return self._events.get(event_id)

    def get_all(self) -> List[Event]:
        """Get all events."""
        return list(self._events.values())

    def update(self, event_id: str, updates: dict) -> Optional[Event]:
        """
        Update an event by id.
        Returns the updated event, or None if not found.
        """
        event = self._events.get(event_id)
        if event is None:
            return None
        for key, value in updates.items():
            if value is not None and hasattr(event, key):
                setattr(event, key, value)
        self._save()
        logger.info("Updated event: %s", event_id)
        return event

    def delete(self, event_id: str) -> bool:
        """Delete an event by id. Returns True if deleted."""
        if event_id in self._events:
            del self._events[event_id]
            self._save()
            logger.info("Deleted event: %s", event_id)
            return True
        return False

    def count(self) -> int:
        return len(self._events)
