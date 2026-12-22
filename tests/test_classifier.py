"""Tests for intent_classifier.classifier module."""

from intent_classifier.classifier import (
    CLASSIFICATION_SYSTEM_PROMPT,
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
        monkeypatch.delenv("CLOUD_API_KEY", raising=False)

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
        """Without API client classifier should still work via deterministic rules."""
        classifier = GigaChatIntentClassifier()

        result = classifier.classify("Найди мероприятия")

        assert isinstance(result, IntentClassificationResult)
        assert result.intent.is_in_scope is True
        assert result.intent.target_entities == ["event"]
        assert result.raw_response == ""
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

    def test_prompt_declares_rewrite_and_filter_contract(self):
        for token in (
            "needs_query_rewrite",
            "rewrite_reason",
            "recommend_with_exclusions",
            "filters",
            "tag_eco_1",
            "tag_don_1",
        ):
            assert token in CLASSIFICATION_SYSTEM_PROMPT

    def test_parse_response_with_rewrite_and_filters(self):
        classifier = GigaChatIntentClassifier()

        raw = '''```json
        {
          "is_in_scope": true,
          "target_entities": ["event"],
          "action_types": ["recommend"],
          "constraints": {"has_exclusions": true},
          "needs_query_rewrite": true,
          "rewrite_reason": "recommend_with_exclusions",
          "filters": {"tags": ["tag_eco_1", "bad_tag"]}
        }
        ```'''

        intent = classifier._parse_response(raw)

        assert intent.needs_query_rewrite is True
        assert intent.rewrite_reason == "recommend_with_exclusions"
        assert intent.filters.tags == ["tag_eco_1"]

    def test_rules_first_skips_llm_for_clear_query(self, monkeypatch):
        classifier = GigaChatIntentClassifier()
        classifier._client = object()

        def fail_if_called(*args, **kwargs):
            raise AssertionError("LLM must not be called for confident rule-based query")

        monkeypatch.setattr("intent_classifier.classifier.chat_completion", fail_if_called)

        result = classifier.classify("Порекомендуй что-нибудь кроме юридической темы")

        assert result.intent.is_in_scope is True
        assert result.intent.needs_query_rewrite is True
        assert result.intent.rewrite_reason == "recommend_with_exclusions"
        assert result.intent.filters.tags == []
        assert result.raw_response == ""

    def test_llm_fallback_used_for_ambiguous_query(self, monkeypatch):
        classifier = GigaChatIntentClassifier()
        classifier._client = object()
        captured = {}

        def fake_chat_completion(client, **kwargs):
            captured.update(kwargs)
            return (
                '{"is_in_scope": true, "target_entities": ["event"], '
                '"needs_query_rewrite": true, "rewrite_reason": "implicit_preferences", '
                '"filters": {"tags": ["tag_eco_1"]}}'
            )

        monkeypatch.setattr("intent_classifier.classifier.chat_completion", fake_chat_completion)

        result = classifier.classify("Посоветуй что-нибудь")

        assert result.intent.needs_query_rewrite is True
        assert result.intent.rewrite_reason == "implicit_preferences"
        assert result.intent.filters.tags == ["tag_eco_1"]
        assert captured["system_prompt"] == CLASSIFICATION_SYSTEM_PROMPT

    def test_llm_fallback_failure_returns_rule_based_intent(self, monkeypatch):
        classifier = GigaChatIntentClassifier()
        classifier._client = object()

        def broken_chat_completion(*args, **kwargs):
            raise RuntimeError("429 Too Many Requests")

        monkeypatch.setattr("intent_classifier.classifier.chat_completion", broken_chat_completion)

        result = classifier.classify("Посоветуй что-нибудь")

        assert result.intent.is_in_scope is True
        assert result.intent.needs_query_rewrite is True
        assert result.intent.rewrite_reason == "implicit_preferences"
        assert result.raw_response == ""
