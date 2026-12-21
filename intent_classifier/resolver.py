"""Resolve rule-extracted features into CompositeUserIntent."""

from __future__ import annotations

from .features import IntentFeatures
from .intent import (
    CompositeUserIntent,
    ContextDependencies,
    IntentConstraints,
    IntentFilters,
)


class IntentResolver:
    """Turn elementary features into a deterministic CompositeUserIntent."""

    def resolve(self, features: IntentFeatures) -> CompositeUserIntent:
        if features.oos_signal:
            return CompositeUserIntent(
                is_in_scope=False,
                target_entities=[],
                action_types=[],
                needs_query_rewrite=False,
                rewrite_reason="",
                retrieval_strategy="naive",
                filters=IntentFilters(),
            )

        # Current knowledge base is events-only; article only for explicit
        # instruction/process questions.
        target_entities = ["article"] if features.article_signal else ["event"]
        action_types = ["recommend"] if features.recommendation_signal else ["list_browse"]

        # Rewrite decision is deterministic:
        # 1) exclusions always need rewrite (preserve topic, add negative constraints);
        # 2) anaphora with dialogue history needs rewrite;
        # 3) vague query without explicit topic may use profile preferences;
        # 4) explicit topic without exclusions/anaphora -> no rewrite (profile must not override it).
        needs_query_rewrite = False
        rewrite_reason = ""
        if features.has_exclusions:
            needs_query_rewrite = True
            rewrite_reason = "recommend_with_exclusions"
        elif features.has_anaphora and features.has_history:
            needs_query_rewrite = True
            rewrite_reason = "dialogue_history_required"
        elif features.implicit_preferences_signal and not features.explicit_topic:
            needs_query_rewrite = True
            rewrite_reason = "implicit_preferences"

        # Strategy selection for modular_v2:
        # - exclusions / anaphora / implicit preferences -> query rewriting
        # - vague query without explicit direction/tags -> HyDE
        # - direct query with explicit topic/tags -> naive
        if needs_query_rewrite:
            retrieval_strategy = "query_rewrite"
        elif target_entities == ["article"] or features.tags:
            retrieval_strategy = "naive"
        else:
            retrieval_strategy = "hyde"

        return CompositeUserIntent(
            is_in_scope=True,
            target_entities=target_entities,
            action_types=action_types,
            constraints=IntentConstraints(
                has_explicit_filters=bool(features.tags),
                has_exclusions=features.has_exclusions,
                has_implicit_preferences=rewrite_reason == "implicit_preferences",
            ),
            context_dependencies=ContextDependencies(
                requires_dialogue_history=rewrite_reason == "dialogue_history_required",
                requires_user_profile=(
                    rewrite_reason in {"implicit_preferences", "recommend_with_exclusions"}
                    or features.has_first_person_interest
                ),
            ),
            needs_query_rewrite=needs_query_rewrite,
            rewrite_reason=rewrite_reason,
            retrieval_strategy=retrieval_strategy,
            filters=IntentFilters(tags=list(features.tags)),
        )


def resolve_intent(features: IntentFeatures) -> CompositeUserIntent:
    """Convenience function for resolving features."""
    return IntentResolver().resolve(features)
