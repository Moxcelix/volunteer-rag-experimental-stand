"""Tests for RAG components: intent analysis, retriever, response generator."""

from intent_classifier.intent import CompositeUserIntent, IntentConstraints
from rag_system.intent_analyzer import IntentAnalysis, analyze_intent
from rag_system.response_generator import ResponseGenerator
from rag_system.retriever import QdrantRetriever, Retriever


class FakeVectorStore:
    def search(self, query_vector, top_k=5, filters=None):
        return [
            (0.91234, {
                "event_id": "e1",
                "title": "Посадка",
                "description": "desc",
                "location": "Парк",
                "tags": ["tag_eco_1"],
            }),
        ]


def test_analyze_intent_oos_skips_actions():
    intent = CompositeUserIntent(is_in_scope=False)

    analysis = analyze_intent(intent)

    assert analysis.is_oos is True
    assert analysis.search_targets == []
    assert analysis.needs_query_rewrite is False


def test_analyze_intent_deduplicates_targets_and_detects_rewrite():
    intent = CompositeUserIntent(
        is_in_scope=True,
        target_entities=["event", "article", "event"],
        constraints=IntentConstraints(has_implicit_preferences=True),
    )

    analysis = analyze_intent(intent)

    assert analysis.search_targets == ["events", "articles"]
    assert analysis.needs_query_rewrite is True
    assert analysis.rewrite_reason == "implicit_preferences"
    assert analysis.is_oos is False


def test_intent_analysis_defaults_are_not_oos():
    assert IntentAnalysis().is_oos is False


def test_qdrant_retriever_maps_payloads():
    retriever = QdrantRetriever(vector_store=FakeVectorStore())

    docs = retriever.search([0.1], "запрос", top_k=3)

    assert docs == [
        {
            "event_id": "e1",
            "title": "Посадка",
            "description": "desc",
            "location": "Парк",
            "tags": ["tag_eco_1"],
            "score": 0.9123,
        }
    ]


def test_retriever_coordinates_targets_and_ignores_unknown():
    retriever = Retriever(vector_store=FakeVectorStore())

    results = retriever.search([0.1], "запрос", ["events", "articles", "unknown"], top_k=2)

    assert [r.store_name for r in results] == ["events", "articles"]
    assert len(results[0].documents) == 1
    assert results[1].documents == []


def test_response_generator_parse_fenced_json(monkeypatch):
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    generator = ResponseGenerator()

    raw = '```json\n{"text": "ok", "events": ["e1"], "intent_detected": false}\n```'
    result = generator._parse_response(raw)

    assert result == {"text": "ok", "events": ["e1"], "intent_detected": False}


def test_response_generator_fallback_counts_flat_docs(monkeypatch):
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    generator = ResponseGenerator()

    result = generator.generate(
        query="найди мероприятия",
        retrieved_docs=[{"event_id": "e1"}, {"event_id": "e2"}],
        target_entities=["event"],
        action_types=["recommend"],
    )

    assert "найдено 2 документов" in result["text"]
    assert result["events"] == []
