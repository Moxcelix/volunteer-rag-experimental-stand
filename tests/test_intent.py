"""Tests for intent_classifier.intent module."""

import json

import pytest

from intent_classifier.intent import (
    CompositeUserIntent,
    ContextDependencies,
    IntentConstraints,
)


class TestCompositeUserIntent:
    """Tests for CompositeUserIntent model."""

    def test_default_values(self):
        """Default values should be empty/False."""
        intent = CompositeUserIntent(is_in_scope=True)

        assert intent.target_entities == []
        assert intent.action_types == []
        assert intent.constraints.has_explicit_filters is False
        assert intent.constraints.has_exclusions is False
        assert intent.constraints.has_implicit_preferences is False
        assert intent.context_dependencies.requires_dialogue_history is False
        assert intent.context_dependencies.requires_user_profile is False

    def test_full_construction(self):
        """Full construction with all fields."""
        intent = CompositeUserIntent(
            is_in_scope=True,
            target_entities=["event", "project"],
            action_types=["recommend", "list_browse"],
            constraints=IntentConstraints(
                has_explicit_filters=True,
                has_exclusions=True,
                has_implicit_preferences=False,
            ),
            context_dependencies=ContextDependencies(
                requires_dialogue_history=True,
                requires_user_profile=True,
            ),
        )

        assert intent.is_in_scope is True
        assert sorted(intent.target_entities) == ["event", "project"]
        assert sorted(intent.action_types) == ["list_browse", "recommend"]

    def test_to_dict(self):
        """to_dict should produce a flat dictionary."""
        intent = CompositeUserIntent(
            is_in_scope=False,
            target_entities=["article"],
        )

        d = intent.to_dict()

        assert d["is_in_scope"] is False
        assert d["target_entities"] == ["article"]
        assert isinstance(d["constraints"], dict)
        assert isinstance(d["context_dependencies"], dict)

    def test_to_json(self):
        """to_json should produce valid JSON string."""
        intent = CompositeUserIntent(is_in_scope=True)
        json_str = intent.to_json()

        parsed = json.loads(json_str)
        assert parsed["is_in_scope"] is True

    def test_from_json(self):
        """from_json should reconstruct the model."""
        intent = CompositeUserIntent(
            is_in_scope=True,
            target_entities=["event"],
            action_types=["recommend"],
        )

        json_str = intent.to_json()
        restored = CompositeUserIntent.from_json(json_str)

        assert restored.is_in_scope == intent.is_in_scope
        assert restored.target_entities == intent.target_entities
        assert restored.action_types == intent.action_types

    def test_from_dict(self):
        """from_dict should reconstruct the model."""
        data = {
            "is_in_scope": True,
            "target_entities": ["project", "article"],
            "action_types": ["explain_details"],
            "constraints": {
                "has_explicit_filters": False,
                "has_exclusions": True,
                "has_implicit_preferences": True,
            },
            "context_dependencies": {
                "requires_dialogue_history": True,
                "requires_user_profile": False,
            },
        }

        intent = CompositeUserIntent.from_dict(data)

        assert intent.is_in_scope is True
        assert sorted(intent.target_entities) == ["article", "project"]
        assert intent.action_types == ["explain_details"]
        assert intent.constraints.has_exclusions is True
        assert intent.context_dependencies.requires_dialogue_history is True

    def test_oos_intent(self):
        """Out-of-scope queries should set is_in_scope=False."""
        intent = CompositeUserIntent(is_in_scope=False)

        assert intent.is_in_scope is False
        # OOS queries typically have no targets or actions
        assert intent.target_entities == []
        assert intent.action_types == []

    def test_enum_validation(self):
        """Invalid enum values should raise validation error."""
        with pytest.raises(Exception):  # Pydantic ValidationError
            CompositeUserIntent(
                is_in_scope=True,
                target_entities=["invalid_entity"],
            )
