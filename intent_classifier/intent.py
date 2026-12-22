"""
Pydantic model for composite user intent.
Represents a multi-dimensional characterization of user's information need.
"""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

VOLUNTEER_TAG_CODES = (
    "tag_eco_1",
    "tag_soc_1",
    "tag_evn_1",
    "tag_int_1",
    "tag_don_1",
)
REWRITE_REASONS = (
    "",
    "implicit_preferences",
    "recommend_with_exclusions",
    "dialogue_history_required",
)
RETRIEVAL_STRATEGIES = ("naive", "hyde", "query_rewrite")


class IntentConstraints(BaseModel):
    model_config = ConfigDict(extra="ignore")

    has_explicit_filters: bool = False
    has_exclusions: bool = False
    has_implicit_preferences: bool = False


class ContextDependencies(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requires_dialogue_history: bool = False
    requires_user_profile: bool = False


class IntentFilters(BaseModel):
    """Structured filters extracted from the query for metadata filtering."""

    model_config = ConfigDict(extra="ignore")

    tags: list[str] = Field(default_factory=list)

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, values: Any) -> list[str]:
        if not values:
            return []
        if isinstance(values, str):
            values = [values]
        result: list[str] = []
        for raw in values:
            code = str(raw).strip()
            if code in VOLUNTEER_TAG_CODES and code not in result:
                result.append(code)
        return result


class CompositeUserIntent(BaseModel):
    is_in_scope: bool
    target_entities: list[
        Literal["event", "project", "article", "user_profile"]
    ] = Field(default_factory=list)
    action_types: list[
        Literal["recommend", "list_browse", "explain_details", "register_apply"]
    ] = Field(default_factory=list)
    constraints: IntentConstraints = Field(default_factory=IntentConstraints)
    context_dependencies: ContextDependencies = Field(default_factory=ContextDependencies)
    # Classifier decides explicitly whether the query needs rewriting before search.
    # None means "not provided" (legacy fallback derives it from constraints).
    needs_query_rewrite: Optional[bool] = None
    rewrite_reason: str = ""
    retrieval_strategy: str = "naive"
    filters: IntentFilters = Field(default_factory=IntentFilters)

    @field_validator("rewrite_reason", mode="before")
    @classmethod
    def normalize_rewrite_reason(cls, value: Any) -> str:
        reason = str(value or "").strip()
        return reason if reason in REWRITE_REASONS else ""

    @field_validator("retrieval_strategy", mode="before")
    @classmethod
    def normalize_retrieval_strategy(cls, value: Any) -> str:
        strategy = str(value or "").strip().lower()
        return strategy if strategy in RETRIEVAL_STRATEGIES else "naive"

    @field_validator("needs_query_rewrite", mode="before")
    @classmethod
    def normalize_needs_query_rewrite(cls, value: Any) -> Optional[bool]:
        if value is None:
            return None
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"true", "yes", "1", "да"}:
                return True
            if low in {"false", "no", "0", "нет", ""}:
                return False
        return bool(value)

    @field_validator("filters", mode="before")
    @classmethod
    def normalize_filters(cls, value: Any) -> Any:
        if value is None:
            return {"tags": []}
        if isinstance(value, list):
            return {"tags": value}
        return value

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
