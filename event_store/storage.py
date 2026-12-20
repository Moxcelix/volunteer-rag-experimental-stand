"""In-memory event store with JSON file persistence."""

from __future__ import annotations

import logging
from typing import Optional

from shared.json_store import JsonFileStore

from .models import Event

logger = logging.getLogger(__name__)


class EventStore(JsonFileStore[Event]):
    """In-memory event store backed by a JSON file on disk."""

    model = Event
    entity_name = "events"

    # -- CRUD ---------------------------------------------------------------

    def create(self, event: Event) -> Event:
        """Create a new event. Returns the event with generated id."""
        self._items[event.id] = event
        self._save()
        logger.info("Created event: %s", event.id)
        return event

    def get(self, event_id: str) -> Optional[Event]:
        """Get an event by id."""
        return self.get_by_id(event_id)

    def update(self, event_id: str, updates: dict) -> Optional[Event]:
        """
        Update an event by id.
        Returns the updated event, or None if not found.
        """
        event = self.get_by_id(event_id)
        if event is None:
            return None
        for key, value in updates.items():
            if key in Event.model_fields and key != "id":
                setattr(event, key, value)
        self._save()
        logger.info("Updated event: %s", event_id)
        return event

    def delete(self, event_id: str) -> bool:
        """Delete an event by id. Returns True if deleted."""
        if event_id in self._items:
            del self._items[event_id]
            self._save()
            logger.info("Deleted event: %s", event_id)
            return True
        return False
