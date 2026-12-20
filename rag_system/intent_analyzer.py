"""Analyze intent and determine RAG pipeline actions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from intent_classifier.intent import CompositeUserIntent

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

    @property
    def is_oos(self) -> bool:
        return self.intent is not None and not self.intent.is_in_scope


def analyze_intent(intent: CompositeUserIntent) -> IntentAnalysis:
    """
    Analyze classified intent and determine what RAG pipeline actions are needed.

    Rules:
    - OOS → no actions, return early
    - target_entities → determines which stores to search
    - constraints / action_types / context_dependencies → query rewrite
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

    # Query rewrite is needed when:
    # 1. Implicit preferences exist (need to infer from context)
    # 2. Action is "recommend" with exclusions (negative constraints)
    # 3. Dialogue history is required (anaphora resolution)
    if intent.constraints.has_implicit_preferences:
        analysis.needs_query_rewrite = True
        analysis.rewrite_reason = "implicit_preferences"
    elif intent.action_types == ["recommend"] and intent.constraints.has_exclusions:
        analysis.needs_query_rewrite = True
        analysis.rewrite_reason = "recommend_with_exclusions"
    elif intent.context_dependencies.requires_dialogue_history:
        analysis.needs_query_rewrite = True
        analysis.rewrite_reason = "dialogue_history_required"

    logger.info(
        "Intent analysis: targets=%s, rewrite=%s (%s)",
        analysis.search_targets,
        analysis.needs_query_rewrite,
        analysis.rewrite_reason,
    )
    return analysis
