"""Pydantic model for the single volunteer user profile."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, field_validator

from event_store.models import TAG_LABELS, VALID_TAGS


class UserProfile(BaseModel):
    """User profile: volunteer interests (tag codes) and free-form about text."""

    interests: List[str] = Field(default_factory=list)
    about: str = Field(default="", max_length=4000)

    @field_validator("interests")
    @classmethod
    def validate_interests(cls, values: List[str]) -> List[str]:
        invalid = set(values) - set(VALID_TAGS)
        if invalid:
            raise ValueError(f"Invalid interests: {invalid}. Valid: {VALID_TAGS}")
        return list(dict.fromkeys(values))

    @field_validator("about")
    @classmethod
    def normalize_about(cls, value: str) -> str:
        return value.strip()

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> UserProfile:
        return cls.model_validate(dict(data))

    def to_prompt_dict(self) -> dict:
        """Profile representation for RAG prompts: interests as Russian labels."""
        return {
            "interests": [TAG_LABELS.get(tag, tag) for tag in self.interests],
            "about": self.about,
        }
