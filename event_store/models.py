"""Pydantic model for volunteer events."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


VALID_TAGS = [
    "tag_eco_1",  # Экологическое
    "tag_soc_1",  # Социальное
    "tag_evn_1",  # Событийное
    "tag_int_1",  # Интеллектуальное
    "tag_don_1",  # Донорское
]

TAG_LABELS = {
    "tag_eco_1": "Экологическое",
    "tag_soc_1": "Социальное",
    "tag_evn_1": "Событийное",
    "tag_int_1": "Интеллектуальное",
    "tag_don_1": "Донорское",
}


class EventBase(BaseModel):
    """Event fields shared by API input schemas and the persisted Event model."""

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=10000)
    date_time: Optional[datetime] = None
    location: str = Field(default="", max_length=500)
    hours: int = Field(ge=0, default=0)
    participation_limit: int = Field(ge=1, default=10)
    participation_count: int = Field(ge=0, default=0)
    tags: List[str] = Field(default_factory=list, validate_default=True)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("tags must have at least one tag")
        invalid = set(v) - set(VALID_TAGS)
        if invalid:
            raise ValueError(f"Invalid tags: {invalid}. Valid: {VALID_TAGS}")
        return list(dict.fromkeys(v))  # unique, preserve order


class Event(EventBase):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> Event:
        return cls.model_validate(dict(data))

    def text_for_embedding(self) -> str:
        """Build a structured text string for vectorization."""
        tag_labels = [TAG_LABELS.get(t, t) for t in self.tags]

        parts = []
        if self.title:
            parts.append(f"Название: {self.title}")
        if self.description:
            parts.append(f"Описание: {self.description}")
        if self.location:
            parts.append(f"Место: {self.location}")
        if tag_labels:
            parts.append(f"Направления: {', '.join(tag_labels)}")

        return "\n".join(parts)

    def vector_payload(self) -> dict:
        """Payload stored in the vector DB alongside the embedding."""
        return {
            "event_id": self.id,
            "title": self.title,
            "description": self.description,
            "tags": self.tags,
            "location": self.location,
        }
