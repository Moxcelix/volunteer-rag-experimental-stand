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


def build_row(
    *,
    index: int,
    query: str,
    expected_event_ids: Sequence[str],
    response: Dict[str, Any],
    token_usage: Dict[str, int] | None = None,
    error: str | None = None,
) -> Dict[str, Any]:
    """Build one benchmark result row with relevance split for predicted ids."""
    expected = [str(value) for value in expected_event_ids]
    expected_set = set(expected)
    predicted = extract_event_ids(response)
    relevant = [event_id for event_id in predicted if event_id in expected_set]
    irrelevant = [event_id for event_id in predicted if event_id not in expected_set]
    tokens = token_usage if token_usage is not None else TokenUsage().to_dict()
    return {
        "index": index,
        "query": query,
        "expected_event_ids": expected,
        "predicted_event_ids": predicted,
        "relevant_event_ids": relevant,
        "irrelevant_event_ids": irrelevant,
        "answer": response.get("text", ""),
        "tokens": tokens,
        "error": error,
    }


def compute_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute micro-averaged precision and token usage statistics over rows."""
    queries_total = len(rows)
    total_predicted = sum(len(row.get("predicted_event_ids", [])) for row in rows)
    total_relevant = sum(len(row.get("relevant_event_ids", [])) for row in rows)
    total_irrelevant = sum(len(row.get("irrelevant_event_ids", [])) for row in rows)
    queries_with_errors = sum(1 for row in rows if row.get("error"))

    def _sum_tokens(key: str) -> int:
        return sum(int((row.get("tokens") or {}).get(key, 0)) for row in rows)

    total_prompt = _sum_tokens("prompt_tokens")
    total_completion = _sum_tokens("completion_tokens")
    total_embedding = _sum_tokens("embedding_tokens")
    total_tokens = _sum_tokens("total_tokens")
    total_llm_calls = _sum_tokens("llm_calls")
    total_embedding_calls = _sum_tokens("embedding_calls")

    return {
        "queries_total": queries_total,
        "queries_completed": queries_total - queries_with_errors,
        "queries_with_errors": queries_with_errors,
        "total_predicted_ids": total_predicted,
        "total_relevant_ids": total_relevant,
        "total_irrelevant_ids": total_irrelevant,
        "micro_precision": round(total_relevant / total_predicted, 4) if total_predicted else 0.0,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_embedding_tokens": total_embedding,
        "total_tokens": total_tokens,
        "avg_tokens_per_query": round(total_tokens / queries_total, 2) if queries_total else 0.0,
        "total_llm_calls": total_llm_calls,
        "avg_llm_calls_per_query": round(total_llm_calls / queries_total, 2) if queries_total else 0.0,
        "total_embedding_calls": total_embedding_calls,
    }
