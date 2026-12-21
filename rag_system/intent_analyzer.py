"""Analyze intent and determine RAG pipeline actions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from intent_classifier.intent import CompositeUserIntent, IntentFilters

logger = logging.getLogger(__name__)

# Maps target_entities values to search store names.
ENTITY_TO_STORE = {
    "event": "events",
    "article": "articles",
    "project": "projects",
}


@dataclass
class IntentAnalysis:
    """Result of intent analysis — what the pipeline should do."""
    intent: Optional[CompositeUserIntent] = None
    needs_query_rewrite: bool = False
    rewrite_reason: str = ""
    search_targets: list[str] = field(default_factory=list)
    filters: IntentFilters = field(default_factory=IntentFilters)
    retrieval_strategy: str = "naive"

    @property
    def is_oos(self) -> bool:
        return self.intent is not None and not self.intent.is_in_scope


def _derive_rewrite_reason(intent: CompositeUserIntent) -> str:
    """Legacy fallback: infer rewrite reason from constraints/context flags."""
    if intent.constraints.has_implicit_preferences:
        return "implicit_preferences"
    if intent.constraints.has_exclusions:
        return "recommend_with_exclusions"
    if intent.context_dependencies.requires_dialogue_history:
        return "dialogue_history_required"
    return ""


def analyze_intent(intent: CompositeUserIntent) -> IntentAnalysis:
    """
    Analyze classified intent and determine what RAG pipeline actions are needed.

    Rules:
    - OOS → no actions, return early
    - target_entities → determines which stores to search (events by default)
    - classifier's needs_query_rewrite/rewrite_reason decide rewrite; when the
      classifier did not provide them (None), legacy constraints-based fallback is used
    - filters.tags → metadata filter for Qdrant (5 volunteer categories)
    """
    analysis = IntentAnalysis(intent=intent)

    # Out of scope — no RAG actions needed
    if not intent.is_in_scope:
        logger.info("Intent is OOS, skipping RAG pipeline")
        return analysis

    # Determine which stores to search based on target entities
    for entity in intent.target_entities:
        store = ENTITY_TO_STORE.get(entity)
        if store and store not in analysis.search_targets:
            analysis.search_targets.append(store)

    # The platform currently stores events; they are the default search target.
    if not analysis.search_targets:
        analysis.search_targets.append("events")

    # Structured filters from classifier (volunteer categories).
    analysis.filters = intent.filters
    analysis.retrieval_strategy = intent.retrieval_strategy or "naive"

    # Query rewrite decision: classifier is authoritative when it returned
    # needs_query_rewrite explicitly; otherwise fall back to legacy heuristic.
    if intent.needs_query_rewrite is True:
        analysis.needs_query_rewrite = True
        analysis.rewrite_reason = (
            intent.rewrite_reason or _derive_rewrite_reason(intent) or "implicit_preferences"
        )
    elif intent.needs_query_rewrite is None:
        reason = _derive_rewrite_reason(intent)
        if reason:
            analysis.needs_query_rewrite = True
            analysis.rewrite_reason = reason
    # needs_query_rewrite is False -> trust classifier, do not rewrite.

    if analysis.needs_query_rewrite:
        analysis.retrieval_strategy = "query_rewrite"
    elif analysis.retrieval_strategy not in {"naive", "hyde"}:
        analysis.retrieval_strategy = "naive"

    logger.info(
        "Intent analysis: targets=%s, filters=%s, rewrite=%s (%s), strategy=%s",
        analysis.search_targets,
        analysis.filters.tags,
        analysis.needs_query_rewrite,
        analysis.rewrite_reason,
        analysis.retrieval_strategy,
    )
    return analysis
