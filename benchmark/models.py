"""Benchmark dataset models and upload template."""

from __future__ import annotations

from typing import Any, List, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Downloadable template: tricky queries; expected ids are filled by the user.
BENCHMARK_TEMPLATE = [
    {
        "query": "Порекомендуй мне мероприятие для юристов",
        "expected_event_ids": [],
    },
    {
        "query": "Порекомендуй мне что-нибудь кроме темы с пожилыми",
        "expected_event_ids": [],
    },
]


class BenchmarkCase(BaseModel):
    """One benchmark query with the expected relevant event ids."""

    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1)
    expected_event_ids: List[str] = Field(default_factory=list)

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
