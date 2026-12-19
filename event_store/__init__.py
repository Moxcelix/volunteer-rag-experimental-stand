"""Event storage module — in-memory store with JSON persistence."""

from .models import Event, TAG_LABELS, VALID_TAGS
from .storage import EventStore

__all__ = ["Event", "EventStore", "VALID_TAGS", "TAG_LABELS"]
