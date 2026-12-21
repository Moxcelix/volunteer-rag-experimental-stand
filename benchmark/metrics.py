"""Benchmark evaluation: event-id extraction, per-row scoring and micro metrics."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from shared.llm_client import TokenUsage

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def extract_event_ids(response: Dict[str, Any]) -> List[str]:
    """
    Extract predicted event ids from a RAG response.

    Uses the structured ``events`` field first and also looks for UUIDs in the
    answer text (in case the LLM mentioned them inline). Duplicates are removed.
    """
    ids: List[str] = []
    raw_events = response.get("events") or []
    if isinstance(raw_events, list):
        for item in raw_events:
            if isinstance(item, str) and item.strip():
                ids.append(item.strip())
    text = response.get("text") or ""
    if isinstance(text, str):
        ids.extend(UUID_RE.findall(text))
    return list(dict.fromkeys(ids))


def _split_predicted(
    predicted: Sequence[str],
    expected: Sequence[str],
    excluded: Sequence[str],
) -> tuple[List[str], List[str], List[str]]:
    expected_set = set(expected)
    excluded_set = set(excluded)
    relevant = [event_id for event_id in predicted if event_id in expected_set]
    irrelevant = [event_id for event_id in predicted if event_id in excluded_set]
    unknown = [
        event_id
        for event_id in predicted
        if event_id not in expected_set and event_id not in excluded_set
    ]
    return relevant, irrelevant, unknown


def build_row(
    *,
    index: int,
    query: str,
    expected_event_ids: Sequence[str],
    excluded_event_ids: Sequence[str] = (),
    response: Dict[str, Any],
    token_usage: Dict[str, int] | None = None,
    error: str | None = None,
) -> Dict[str, Any]:
    """Build one benchmark result row.

    expected_event_ids — suitable events (predicted id here is relevant);
    excluded_event_ids — unsuitable events (predicted id here is irrelevant);
    ids from neither list are stored as unknown_event_ids (not judged).
    """
    expected = [str(value) for value in expected_event_ids]
    excluded = [str(value) for value in excluded_event_ids]
    predicted = extract_event_ids(response)
    relevant, irrelevant, unknown = _split_predicted(predicted, expected, excluded)
    tokens = token_usage if token_usage is not None else TokenUsage().to_dict()
    return {
        "index": index,
        "query": query,
        "expected_event_ids": expected,
        "excluded_event_ids": excluded,
        "predicted_event_ids": predicted,
        "relevant_event_ids": relevant,
        "irrelevant_event_ids": irrelevant,
        "unknown_event_ids": unknown,
        "answer": response.get("text", ""),
        "tokens": tokens,
        "error": error,
    }


def relabel_row(
    row: Dict[str, Any],
    *,
    expected_event_ids: Sequence[str],
    excluded_event_ids: Sequence[str],
) -> Dict[str, Any]:
    """Recompute relevant/irrelevant/unknown ids after benchmark cases change."""
    expected = [str(value) for value in expected_event_ids]
    excluded = [str(value) for value in excluded_event_ids]
    predicted = list(row.get("predicted_event_ids") or [])
    relevant, irrelevant, unknown = _split_predicted(predicted, expected, excluded)
    updated = dict(row)
    updated["expected_event_ids"] = expected
    updated["excluded_event_ids"] = excluded
    updated["relevant_event_ids"] = relevant
    updated["irrelevant_event_ids"] = irrelevant
    updated["unknown_event_ids"] = unknown
    return updated


def compute_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute micro-averaged precision and token usage over completed rows.

    micro_precision = relevant / (relevant + irrelevant): only predictions from
    labelled id sets (expected/excluded) are judged; unknown ids are reported
    separately and do not penalize the answer for not listing all suitable
    events. Error rows are excluded from quality metrics and per-query token
    averages, but reported via queries_with_errors / failed_tokens.
    """
    queries_total = len(rows)
    completed = [row for row in rows if not row.get("error")]
    queries_completed = len(completed)
    queries_with_errors = queries_total - queries_completed

    total_predicted = sum(len(row.get("predicted_event_ids", [])) for row in completed)
    total_relevant = sum(len(row.get("relevant_event_ids", [])) for row in completed)
    total_irrelevant = sum(len(row.get("irrelevant_event_ids", [])) for row in completed)
    total_unknown = sum(len(row.get("unknown_event_ids", [])) for row in completed)
    labelled = total_relevant + total_irrelevant

    def _sum_tokens(source: Sequence[Dict[str, Any]], key: str) -> int:
        return sum(int((row.get("tokens") or {}).get(key, 0)) for row in source)

    total_prompt = _sum_tokens(rows, "prompt_tokens")
    total_completion = _sum_tokens(rows, "completion_tokens")
    total_embedding = _sum_tokens(rows, "embedding_tokens")
    total_tokens = _sum_tokens(rows, "total_tokens")
    total_llm_calls = _sum_tokens(rows, "llm_calls")
    total_embedding_calls = _sum_tokens(rows, "embedding_calls")
    completed_tokens = _sum_tokens(completed, "total_tokens")
    completed_llm_calls = _sum_tokens(completed, "llm_calls")

    return {
        "queries_total": queries_total,
        "queries_completed": queries_completed,
        "queries_with_errors": queries_with_errors,
        "total_predicted_ids": total_predicted,
        "total_relevant_ids": total_relevant,
        "total_irrelevant_ids": total_irrelevant,
        "total_unknown_ids": total_unknown,
        "micro_precision": round(total_relevant / labelled, 4) if labelled else 0.0,
        "micro_precision_all": round(total_relevant / total_predicted, 4) if total_predicted else 0.0,
        "unknown_prediction_rate": round(total_unknown / total_predicted, 4) if total_predicted else 0.0,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_embedding_tokens": total_embedding,
        "total_tokens": total_tokens,
        "total_tokens_completed": completed_tokens,
        "failed_tokens": total_tokens - completed_tokens,
        "avg_tokens_per_query": round(completed_tokens / queries_completed, 2) if queries_completed else 0.0,
        "total_llm_calls": total_llm_calls,
        "avg_llm_calls_per_query": round(completed_llm_calls / queries_completed, 2) if queries_completed else 0.0,
        "total_embedding_calls": total_embedding_calls,
    }
