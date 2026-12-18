"""
Pydantic model for composite user intent.
Represents a multi-dimensional characterization of user's information need.
"""

import json
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class IntentConstraints(BaseModel):
    model_config = ConfigDict(extra="ignore")

    has_explicit_filters: bool = False
    has_exclusions: bool = False
    has_implicit_preferences: bool = False


class ContextDependencies(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requires_dialogue_history: bool = False
    requires_user_profile: bool = False


class CompositeUserIntent(BaseModel):
    is_in_scope: bool
    target_entities: list[
        Literal["event", "project", "article", "user_profile"]
    ] = Field(default_factory=list)
    action_types: list[
        Literal["recommend", "list_browse", "explain_details", "register_apply"]
    ] = Field(default_factory=list)
    constraints: IntentConstraints = Field(default_factory=lambda: IntentConstraints(
        has_explicit_filters=False,
        has_exclusions=False,
        has_implicit_preferences=False,
    ))
    context_dependencies: ContextDependencies = Field(default_factory=lambda: ContextDependencies(
        requires_dialogue_history=False,
        requires_user_profile=False,
    ))

    def to_dict(self) -> dict:
        return self.model_dump()

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, data: str) -> "CompositeUserIntent":
        return cls.model_validate_json(data)

    @classmethod
    def from_dict(cls, data: dict) -> "CompositeUserIntent":
        return cls.model_validate(data)


class IntentClassificationResult(BaseModel):
    """Result of intent classification with optional metadata."""
    intent: CompositeUserIntent
    raw_response: str = ""
    model_name: str = ""
