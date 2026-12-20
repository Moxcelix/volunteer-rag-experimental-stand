"""Analyze intent and determine RAG pipeline actions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from intent_classifier.intent import CompositeUserIntent

logger = logging.getLogger(__name__)


@dataclass
class IntentAnalysis:
    """Result of intent analysis — what the pipeline should do."""
    needs_query_rewrite: bool = False
    needs_event_search: bool = False
    needs_article_search: bool = False
    needs_project_search: bool = False
    rewrite_reason: str = ""
    search_targets: list[str] = field(default_factory=list)

    @property
    def is_oos(self) -> bool:
        return not self.intent.is_in_scope

    def __post_init__(self) -> None:
        if not hasattr(self, "intent"):
            self.intent: CompositeUserIntent | None = None


def analyze_intent(intent: CompositeUserIntent) -> IntentAnalysis:
    """
    Analyze classified intent and determine what RAG pipeline actions are needed.

    Rules:
    - OOS → no actions, return early
    - target_entities → determines which stores to search
    - action_types → determines if query rewrite is needed
    - constraints → determines if query needs filter extraction
    - context_dependencies → determines if history context is relevant
    """
    analysis = IntentAnalysis()
    analysis.intent = intent

    # Out of scope — no RAG actions needed
    if not intent.is_in_scope:
        logger.info("Intent is OOS, skipping RAG pipeline")
        return analysis

    # Determine which stores to search based on target entities
    for entity in intent.target_entities:
        if entity == "event":
            analysis.needs_event_search = True
            analysis.search_targets.append("events")
        elif entity == "article":
            analysis.needs_article_search = True
            analysis.search_targets.append("articles")
        elif entity == "project":
            analysis.needs_project_search = True
            analysis.search_targets.append("projects")

    # Determine if query rewrite is needed
    # Rewrite needed when:
    # 1. Implicit preferences exist (need to infer from context)
    # 2. Action is "recommend" with exclusions (need to formulate negative constraints)
    # 3. Dialogue history is required (need to resolve anaphora)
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
        "Intent analysis: targets=%s, rewrite=%s (%s), event_search=%s, article_search=%s, project_search=%s",
        analysis.search_targets,
        analysis.needs_query_rewrite,
        analysis.rewrite_reason,
        analysis.needs_event_search,
        analysis.needs_article_search,
        analysis.needs_project_search,
    )
    return analysis
