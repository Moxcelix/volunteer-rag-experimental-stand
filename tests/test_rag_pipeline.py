"""Tests for RAG components: intent analysis, retriever, response generator."""

from intent_classifier.intent import (
    CompositeUserIntent,
    IntentClassificationResult,
    IntentConstraints,
)
from rag_system import query_rewriter as query_rewriter_module
from rag_system.intent_analyzer import IntentAnalysis, analyze_intent
from rag_system.naive_pipeline import NaiveRagPipeline
from rag_system.pipeline import RagPipeline
from rag_system.query_rewriter import QueryRewriter
from rag_system.response_generator import ResponseGenerator
from rag_system.retriever import QdrantRetriever, Retriever
from shared.llm_client import TokenUsage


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


def test_analyze_intent_rewrites_any_exclusion():
    intent = CompositeUserIntent(
        is_in_scope=True,
        target_entities=["event"],
        action_types=["list_browse"],
        constraints=IntentConstraints(has_exclusions=True),
    )

    analysis = analyze_intent(intent)

    assert analysis.needs_query_rewrite is True
    assert analysis.rewrite_reason == "recommend_with_exclusions"


def test_query_rewriter_prompt_uses_profile_and_exclusions(monkeypatch):
    captured = {}

    def fake_chat_completion(client, **kwargs):
        captured.update(kwargs)
        return "экологические и социальные мероприятия, кроме юридической темы"

    monkeypatch.setattr(query_rewriter_module, "chat_completion", fake_chat_completion)
    rewriter = QueryRewriter(api_key=None)
    rewriter._client = object()

    result = rewriter.rewrite(
        "Порекомендуй что-нибудь кроме юридической темы",
        "recommend_with_exclusions",
        profile={
            "interests": ["Экологическое", "Социальное"],
            "about": "Юрист, люблю эко-проекты",
        },
    )

    assert result == "экологические и социальные мероприятия, кроме юридической темы"
    assert "Экологическое, Социальное" in captured["user_prompt"]
    assert "о себе: Юрист, люблю эко-проекты" in captured["user_prompt"]
    assert "удали её оттуда" in captured["system_prompt"]
    assert "recommend_with_exclusions" in captured["user_prompt"]


def test_modular_pipeline_passes_profile_to_rewriter():
    class FakeClassifier:
        def classify(self, query, history=None, usage=None):
            intent = CompositeUserIntent(
                is_in_scope=True,
                target_entities=["event"],
                action_types=["recommend"],
                constraints=IntentConstraints(has_exclusions=True),
            )
            return IntentClassificationResult(intent=intent, raw_response="{}", model_name="fake")

    class RecordingRewriter:
        def __init__(self):
            self.profile = None

        def rewrite(self, query, reason, context=None, profile=None, usage=None):
            self.profile = profile
            return "переписанный запрос"

    pipeline = RagPipeline(intent_classifier=FakeClassifier(), vector_store=FakeVectorStore())
    pipeline.rewriter = RecordingRewriter()
    pipeline.generator = FakeGenerator()
    profile = {"interests": ["Экологическое"], "about": "Люблю природу"}

    result = pipeline.run("Порекомендуй кроме юридической темы", profile=profile)

    assert pipeline.rewriter.profile == profile
    assert result["rewritten_query"] == "переписанный запрос"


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


class FakeEmbeddingClient:
    def embed(self, text, usage=None):
        if usage is not None:
            usage.embedding_calls += 1
            usage.embedding_tokens += 7
            usage.total_tokens += 7
        return [0.1, 0.2]


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, query, retrieved_docs, target_entities, action_types, usage=None):
        self.calls.append((query, retrieved_docs, target_entities, action_types))
        return {"text": "ok", "events": ["e1"], "intent_detected": True}


def test_naive_pipeline_flow_and_token_usage():
    generator = FakeGenerator()
    pipeline = NaiveRagPipeline(
        embedding_client=FakeEmbeddingClient(),
        retriever=Retriever(vector_store=FakeVectorStore()),
        generator=generator,
    )
    tracker = TokenUsage()

    result = pipeline.run("найди мероприятия", usage=tracker)

    assert result["rag_type"] == "naive"
    assert result["rewritten_query"] == "найди мероприятия"
    assert result["response"]["events"] == ["e1"]
    assert result["search_results"][0]["store"] == "events"
    assert result["search_results"][0]["count"] == 1
    assert result["token_usage"]["embedding_tokens"] == 7
    assert tracker.embedding_calls == 1
    query, docs, entities, actions = generator.calls[0]
    assert query == "найди мероприятия"
    assert len(docs) == 1 and docs[0]["event_id"] == "e1"
    assert entities == [] and actions == []
