"""Tests for intent_classifier.classifier module."""

import json

import pytest

from intent_classifier.classifier import (
    GigaChatIntentClassifier,
    IntentClassificationResult,
)
from intent_classifier.intent import CompositeUserIntent


class TestIntentClassificationResult:
    """Tests for IntentClassificationResult model."""

    def test_result_creation(self):
        """Result should store intent, raw response and model name."""
        intent = CompositeUserIntent(is_in_scope=True)
        result = IntentClassificationResult(
            intent=intent,
            raw_response='{"is_in_scope": true}',
            model_name="GigaChat",
        )

        assert result.intent.is_in_scope is True
        assert result.raw_response == '{"is_in_scope": true}'
        assert result.model_name == "GigaChat"


class TestGigaChatIntentClassifier:
    """Tests for GigaChatIntentClassifier."""

    def test_init_no_credentials(self, monkeypatch):
        """Classifier should init without credentials (mock mode)."""
        # Ensure no env var is set
        monkeypatch.delenv("GIGACHAT_TOKEN", raising=False)

        classifier = GigaChatIntentClassifier()

        assert classifier.model_name == "GigaChat/GigaChat-4-708B-A41"
        assert classifier.temperature == 0.0
        # Client should be None in mock mode
        assert classifier._client is None

    def test_init_with_temperature(self):
        """Classifier should accept custom temperature."""
        classifier = GigaChatIntentClassifier(temperature=0.7)

        assert classifier.temperature == 0.7

    def test_classify_mock_mode(self):
        """Mock mode should return default intent without API call."""
        classifier = GigaChatIntentClassifier()

        result = classifier.classify("Найди мероприятия")

        assert isinstance(result, IntentClassificationResult)
        assert result.intent.is_in_scope is False
        assert result.raw_response == "{}"
        assert result.model_name == "GigaChat/GigaChat-4-708B-A41"

    def test_classify_with_history_mock_mode(self):
        """Mock mode should accept history without errors."""
        classifier = GigaChatIntentClassifier()

        history = [
            ("user", "Покажи мероприятия в Москве"),
            ("assistant", "Вот список: ..."),
        ]

        result = classifier.classify("А в Питере?", history)

        assert isinstance(result, IntentClassificationResult)

    def test_classify_batch_mock_mode(self):
        """Batch classification should work in mock mode."""
        classifier = GigaChatIntentClassifier()

        queries = ["query1", "query2", "query3"]
        results = classifier.classify_batch(queries)

        assert len(results) == 3
        for result in results:
            assert isinstance(result, IntentClassificationResult)

    def test_classify_batch_with_histories(self):
        """Batch classification with per-query histories."""
        classifier = GigaChatIntentClassifier()

        queries = ["q1", "q2"]
        histories = [
            [("user", "prev1")],
            None,
        ]

        results = classifier.classify_batch(queries, histories)

        assert len(results) == 2

    def test_parse_response_strips_markdown(self):
        """Parser should strip markdown code fences."""
        classifier = GigaChatIntentClassifier()

        raw = '''```json
{
  "is_in_scope": true,
  "target_entities": ["event"]
}
```'''

        intent = classifier._parse_response(raw)

        assert intent.is_in_scope is True
        assert intent.target_entities == ["event"]

    def test_parse_response_no_markdown(self):
        """Parser should handle raw JSON without markdown."""
        classifier = GigaChatIntentClassifier()

        raw = '{"is_in_scope": false}'

        intent = classifier._parse_response(raw)

        assert intent.is_in_scope is False
