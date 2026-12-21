"""Tests for Modular RAG v2: intent-driven naive / HyDE / query-rewrite routing."""

from intent_classifier.classifier import GigaChatIntentClassifier
from rag_system.pipeline_v2 import RagPipelineV2
from rag_system.retriever import SearchResult


class FakeEmbeddingClient:
    def __init__(self):
        self.texts = []

    def embed(self, text, usage=None):
        self.texts.append(text)
        if usage is not None:
            usage.embedding_calls += 1
            usage.embedding_tokens += 1
            usage.total_tokens += 1
        return [0.1, 0.2]


class FakeHyDE:
    def __init__(self, text="юридическая просветительская встреча для школьников"):
        self.text = text
        self.calls = []

    def generate(self, query, history=None, profile=None, usage=None):
        self.calls.append(query)
        if usage is not None:
            usage.llm_calls += 1
        return self.text


class FakeRewriter:
    def __init__(self):
        self.calls = []

    def rewrite(self, query, reason, context=None, profile=None, usage=None):
        self.calls.append((query, reason, context, profile))
        return "переписанный запрос"


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query_vector, query_text, targets, top_k=5, filters=None):
        self.calls.append({"query": query_text, "targets": list(targets), "filters": filters})
        return [SearchResult(
            store_name=targets[0],
            documents=[{"event_id": "e1", "title": "T", "score": 0.9}],
            query=query_text,
        )]


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, query, retrieved_docs, target_entities, action_types, usage=None):
        self.calls.append({"query": query, "docs": retrieved_docs, "entities": target_entities})
        return {"text": "ok", "events": ["e1"], "intent_detected": True}


def _make_pipeline():
    pipeline = RagPipelineV2(intent_classifier=GigaChatIntentClassifier())
    pipeline.embedding_client = FakeEmbeddingClient()
    pipeline.hyde_generator = FakeHyDE()
    pipeline.rewriter = FakeRewriter()
    pipeline.retriever = FakeRetriever()
    pipeline.generator = FakeGenerator()
    return pipeline


def test_naive_routing_for_explicit_direction():
    pipeline = _make_pipeline()

    result = pipeline.run("Порекомендуй эко-мероприятия")

    assert result["retrieval_strategy"] == "naive"
    assert result["hyde_query"] is None
    assert pipeline.hyde_generator.calls == []
    assert pipeline.rewriter.calls == []
    assert pipeline.embedding_client.texts == ["Порекомендуй эко-мероприятия"]
    assert pipeline.retriever.calls[0]["filters"] == {"tags": ["tag_eco_1"]}
    assert pipeline.generator.calls[0]["query"] == "Порекомендуй эко-мероприятия"


def test_hyde_routing_uses_hypothetical_and_original_queries():
    pipeline = _make_pipeline()

    result = pipeline.run("Порекомендуй мне мероприятие для юристов")

    assert result["retrieval_strategy"] == "hyde"
    assert result["hyde_query"] == "юридическая просветительская встреча для школьников"
    assert pipeline.hyde_generator.calls == ["Порекомендуй мне мероприятие для юристов"]
    assert pipeline.embedding_client.texts == [
        "юридическая просветительская встреча для школьников",
        "Порекомендуй мне мероприятие для юристов",
    ]
    assert [call["query"] for call in pipeline.retriever.calls] == [
        "юридическая просветительская встреча для школьников",
        "Порекомендуй мне мероприятие для юристов",
    ]
    assert pipeline.generator.calls[0]["query"] == "Порекомендуй мне мероприятие для юристов"
    assert result["search_results"][0]["count"] == 1


def test_hyde_fallback_to_naive_when_generation_unavailable():
    pipeline = _make_pipeline()
    pipeline.hyde_generator = FakeHyDE(text=None)

    result = pipeline.run("Порекомендуй мне мероприятие для юристов")

    assert result["retrieval_strategy"] == "naive"
    assert pipeline.embedding_client.texts == ["Порекомендуй мне мероприятие для юристов"]
    assert pipeline.generator.calls[0]["query"] == "Порекомендуй мне мероприятие для юристов"


def test_query_rewrite_routing_for_exclusion():
    pipeline = _make_pipeline()

    result = pipeline.run("Порекомендуй что-нибудь кроме юридической темы")

    assert result["retrieval_strategy"] == "query_rewrite"
    assert result["rewritten_query"] == "переписанный запрос"
    assert pipeline.hyde_generator.calls == []
    reason = pipeline.rewriter.calls[0][1]
    assert reason == "recommend_with_exclusions"
    assert pipeline.embedding_client.texts == ["переписанный запрос"]
    assert pipeline.generator.calls[0]["query"] == "переписанный запрос"
