"""Benchmark dataset models, persistence model and upload template."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Tuple
import uuid

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

# Downloadable template: two id sets per query.
BENCHMARK_TEMPLATE = [
    {
        "query": "Порекомендуй мне мероприятие для юристов",
        "expected_event_ids": [],
        "excluded_event_ids": [],
    },
    {
        "query": "Порекомендуй мне что-нибудь кроме темы с пожилыми",
        "expected_event_ids": [],
        "excluded_event_ids": [],
    },
]


class BenchmarkCase(BaseModel):
    """One benchmark query with suitable and unsuitable event ids."""

    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1)
    # Suitable events: predicted ids from this set are counted as relevant.
    expected_event_ids: List[str] = Field(default_factory=list)
    # Unsuitable events (e.g. forbidden topic): predicted ids from this set are irrelevant.
    excluded_event_ids: List[str] = Field(default_factory=list)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned

    @field_validator("expected_event_ids")
    @classmethod
    def normalize_expected_ids(cls, values: List[str]) -> List[str]:
        cleaned = [str(value).strip() for value in values if str(value).strip()]
        return list(dict.fromkeys(cleaned))

    @field_validator("excluded_event_ids")
    @classmethod
    def normalize_excluded_ids(cls, values: List[str]) -> List[str]:
        cleaned = [str(value).strip() for value in values if str(value).strip()]
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def validate_disjoint(self) -> "BenchmarkCase":
        overlap = set(self.expected_event_ids) & set(self.excluded_event_ids)
        if overlap:
            raise ValueError(
                f"event ids cannot be both expected and excluded: {sorted(overlap)}"
            )
        return self


class Benchmark(BaseModel):
    """Stored benchmark dataset (multiple benchmarks persisted in one JSON file)."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(default="Бенчмарк", min_length=1, max_length=200)
    cases: List[BenchmarkCase] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> "Benchmark":
        return cls.model_validate(dict(data))


def apply_case_feedback(case: BenchmarkCase, event_id: str, label: str) -> BenchmarkCase:
    """Apply a like/dislike to one event id of a benchmark case.

    like -> add to expected_event_ids (and remove from excluded);
    dislike -> add to excluded_event_ids (and remove from expected).
    """
    eid = str(event_id).strip()
    if not eid:
        raise ValueError("event_id must not be empty")

    expected = list(case.expected_event_ids)
    excluded = list(case.excluded_event_ids)

    if label == "like":
        excluded = [item for item in excluded if item != eid]
        if eid not in expected:
            expected.append(eid)
    elif label == "dislike":
        expected = [item for item in expected if item != eid]
        if eid not in excluded:
            excluded.append(eid)
    else:
        raise ValueError(f"Unknown feedback label: {label}")

    return BenchmarkCase(
        query=case.query,
        expected_event_ids=expected,
        excluded_event_ids=excluded,
    )


def parse_benchmark_cases(data: Any) -> Tuple[List[BenchmarkCase], List[dict]]:
    """
    Validate raw JSON benchmark data.

    Returns (valid_cases, errors) where errors have 1-based row numbers.
    Raises ValueError when the top-level JSON value is not a list.
    """
    if not isinstance(data, list):
        raise ValueError("Benchmark JSON must be an array of benchmark objects")

    cases: List[BenchmarkCase] = []
    errors: List[dict] = []
    for index, item in enumerate(data):
        try:
            cases.append(BenchmarkCase.model_validate(item))
        except ValidationError as exc:
            errors.append({"row": index + 1, "error": str(exc)})
    return cases, errors

