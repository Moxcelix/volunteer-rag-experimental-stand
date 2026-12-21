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
from rag_system.retriever import QdrantRetriever, Retriever, SearchResult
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


def test_analyze_intent_respects_classifier_rewrite_decision():
    intent = CompositeUserIntent(
        is_in_scope=True,
        target_entities=["event"],
        constraints=IntentConstraints(has_exclusions=True),
        needs_query_rewrite=True,
        rewrite_reason="recommend_with_exclusions",
    )
    analysis = analyze_intent(intent)
    assert analysis.needs_query_rewrite is True
    assert analysis.rewrite_reason == "recommend_with_exclusions"
    assert analysis.search_targets == ["events"]

    disabled = CompositeUserIntent(
        is_in_scope=True,
        target_entities=["event"],
        constraints=IntentConstraints(has_exclusions=True),
        needs_query_rewrite=False,
        rewrite_reason="",
    )
    disabled_analysis = analyze_intent(disabled)
    assert disabled_analysis.needs_query_rewrite is False
    assert disabled_analysis.rewrite_reason == ""


def test_analyze_intent_carries_filters_and_defaults_events():
    intent = CompositeUserIntent(
        is_in_scope=True,
        filters={"tags": ["tag_eco_1", "tag_don_1"]},
    )

    analysis = analyze_intent(intent)

    assert analysis.search_targets == ["events"]
    assert analysis.filters.tags == ["tag_eco_1", "tag_don_1"]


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


class CaptureRetriever:
    def __init__(self, responder=None):
        self.calls = []
        self._responder = responder or (
            lambda targets, filters: [
                SearchResult(
                    store_name=targets[0],
                    documents=[{"event_id": "e1", "title": "Событие"}],
                    query="q",
                )
            ]
            if "events" in targets
            else []
        )
        self.search_results = []

    def search(self, query_vector, query_text, targets, top_k=5, filters=None):
        self.calls.append({"targets": list(targets), "filters": filters})
        return self._responder(targets, filters)


def test_modular_pipeline_passes_intent_filters_to_retriever():
    class FilterClassifier:
        def classify(self, query, history=None, usage=None):
            intent = CompositeUserIntent(
                is_in_scope=True,
                target_entities=["event"],
                action_types=["recommend"],
                needs_query_rewrite=False,
                rewrite_reason="",
                filters={"tags": ["tag_eco_1"]},
            )
            return IntentClassificationResult(intent=intent, raw_response="{}", model_name="fake")

    retriever = CaptureRetriever()
    pipeline = RagPipeline(
        intent_classifier=FilterClassifier(),
        embedding_client=FakeEmbeddingClient(),
        vector_store=FakeVectorStore(),
    )
    pipeline.retriever = retriever
    pipeline.generator = FakeGenerator()

    result = pipeline.run("порекомендуй эко-мероприятие")

    assert retriever.calls[0]["targets"] == ["events"]
    assert retriever.calls[0]["filters"] == {"tags": ["tag_eco_1"]}
    assert result["analysis"]["filters"] == {"tags": ["tag_eco_1"]}
    assert result["search_results"][0]["count"] == 1


def test_modular_pipeline_falls_back_to_events_when_targets_empty():
    class ArticleClassifier:
        def classify(self, query, history=None, usage=None):
            intent = CompositeUserIntent(
                is_in_scope=True,
                target_entities=["article"],
                action_types=["recommend"],
                needs_query_rewrite=False,
                rewrite_reason="",
            )
            return IntentClassificationResult(intent=intent, raw_response="{}", model_name="fake")

    retriever = CaptureRetriever()
    pipeline = RagPipeline(
        intent_classifier=ArticleClassifier(),
        embedding_client=FakeEmbeddingClient(),
        vector_store=FakeVectorStore(),
    )
    pipeline.retriever = retriever
    pipeline.generator = FakeGenerator()

    result = pipeline.run("где сдать батарейки?")

    assert [call["targets"] for call in retriever.calls] == [["articles"], ["events"]]
    assert result["search_results"][0]["store"] == "events"
    assert result["search_results"][0]["count"] == 1


def test_qdrant_retriever_passes_filters_to_vector_store():
    class FilterAwareVectorStore:
        def __init__(self):
            self.filters = "unset"

        def search(self, query_vector, top_k=5, filters=None):
            self.filters = filters
            return []

    vector_store = FilterAwareVectorStore()
    retriever = QdrantRetriever(vector_store=vector_store)

    retriever.search([0.1], "q", top_k=2, filters={"tags": ["tag_eco_1"]})

    assert vector_store.filters == {"tags": ["tag_eco_1"]}
