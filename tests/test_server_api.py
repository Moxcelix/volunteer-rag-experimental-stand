"""Smoke tests for the FastAPI server (offline: fake vector store, no API key)."""

import importlib
import json
import sys
import time

import pytest
from fastapi.testclient import TestClient


class FakeVectorStore:
    """In-memory stand-in for QdrantVectorStore."""

    def __init__(self) -> None:
        self.points = {}

    def init_collection(self) -> None:
        pass

    def upsert(self, doc_id, vector, metadata) -> None:
        self.points[doc_id] = {"vector": vector, "payload": metadata}

    def delete(self, doc_id) -> bool:
        return self.points.pop(doc_id, None) is not None

    def existing_ids(self, doc_ids):
        return {doc_id for doc_id in doc_ids if doc_id in self.points}

    def search(self, query_vector, top_k=5, filters=None):
        return [
            (0.87, point["payload"])
            for point in list(self.points.values())[:top_k]
        ]

    def count(self) -> int:
        return len(self.points)


@pytest.fixture
def api(tmp_path, monkeypatch):
    """Import the server with an isolated data dir and offline dependencies."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    sys.modules.pop("server", None)

    server = importlib.import_module("server")
    fake_vector_store = FakeVectorStore()

    monkeypatch.setattr(server, "vector_db", fake_vector_store)
    for pipeline in server.rag_pipelines.values():
        retriever = getattr(pipeline, "retriever", None)
        if retriever is not None:
            monkeypatch.setattr(
                retriever.qdrant,
                "_vector_store",
                fake_vector_store,
            )

    def fake_embed(text, usage=None):
        if usage is not None:
            usage.embedding_calls += 1
            usage.embedding_tokens += 5
            usage.total_tokens += 5
        return [0.1, 0.2]

    monkeypatch.setattr(server.embedding_client, "embed", fake_embed)

    with TestClient(server.app) as client:
        yield server, client, fake_vector_store


def _event_payload(**overrides) -> dict:
    payload = {
        "title": "Посадка деревьев",
        "description": "desc",
        "date_time": "2026-04-15T10:00",
        "location": "Парк",
        "hours": 4,
        "participation_limit": 30,
        "tags": ["tag_eco_1"],
    }
    payload.update(overrides)
    return payload


def test_events_crud_and_search(api):
    _, client, fake_vector_store = api

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["events_count"] == 0

    created = client.post("/api/events", json=_event_payload())
    assert created.status_code == 201
    event_id = created.json()["id"]
    assert fake_vector_store.count() == 1

    listed = client.get("/api/events").json()
    assert listed["total"] == 1
    assert listed["items"][0]["title"] == "Посадка деревьев"

    updated = client.put(f"/api/events/{event_id}", json={"title": "Новое название"})
    assert updated.status_code == 200
    assert client.get(f"/api/events/{event_id}").json()["title"] == "Новое название"

    # Invalid tag on partial update must not corrupt the stored event.
    invalid = client.put(f"/api/events/{event_id}", json={"tags": ["bad_tag"]})
    assert invalid.status_code == 422
    assert client.get(f"/api/events/{event_id}").json()["tags"] == ["tag_eco_1"]

    search = client.post("/api/search", json={"query": "деревья", "top_k": 5})
    assert search.status_code == 200
    assert search.json()[0]["event_id"] == event_id

    assert client.delete(f"/api/events/{event_id}").status_code == 200
    assert client.get(f"/api/events/{event_id}").status_code == 404
    assert fake_vector_store.count() == 0


def test_template_import_and_seed(api):
    _, client, _ = api

    template = client.get("/api/template").json()
    assert len(template) == 3
    assert "participation_count" in template[0]

    payload = [
        {"title": "Новое событие", "tags": ["tag_soc_1"]},
        {"title": "Новое событие", "tags": ["tag_soc_1"]},
        {"title": "Без тегов"},
    ]
    response = client.post(
        "/api/import",
        files={
            "file": (
                "events.json",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert response.status_code == 200
    assert response.json()["created"] == 1
    assert response.json()["skipped"] == 1
    assert response.json()["errors"] == 1

    # Store already has an event, so seeding is skipped.
    assert "skipping" in client.post("/api/seed").json()["message"]


def test_seed_on_empty_store(api):
    _, client, _ = api

    response = client.post("/api/seed")

    assert response.status_code == 201
    assert response.json()["count"] == 4
    assert client.get("/api/events").json()["total"] == 4


def test_chat_session_flow(api):
    _, client, _ = api

    created = client.post("/api/chats")
    assert created.status_code == 201
    session_id = created.json()["id"]

    response = client.post(
        f"/api/chats/{session_id}/message",
        json={"content": "Найди мероприятия в Москве"},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["messages"]) == 2
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][1]["content"]
    usage = data["messages"][1]["usage"]
    assert usage is not None
    assert "total_tokens" in usage and "llm_calls" in usage

    chats = client.get("/api/chats").json()
    assert chats[0]["message_count"] == 2
    assert client.get(f"/api/chats/{session_id}").json()["messages"][1]["usage"] is not None

    assert client.delete(f"/api/chats/{session_id}").status_code == 200
    assert client.get(f"/api/chats/{session_id}").status_code == 404


def test_chat_can_select_rag_type(api):
    _, client, _ = api

    types = client.get("/api/rag-types").json()
    assert {item["id"] for item in types} == {"naive", "modular", "modular_v2", "modular_v3"}

    session_id = client.post("/api/chats").json()["id"]

    naive_response = client.post(
        f"/api/chats/{session_id}/message",
        json={"content": "Найди мероприятия", "rag_type": "naive"},
    )
    assert naive_response.status_code == 200
    naive_usage = naive_response.json()["messages"][-1]["usage"]
    # Naive RAG calls embeddings even when the LLM key is absent.
    assert naive_usage["embedding_calls"] == 1
    assert naive_usage["total_tokens"] == 5

    modular_response = client.post(
        f"/api/chats/{session_id}/message",
        json={"content": "Найди мероприятия", "rag_type": "modular"},
    )
    assert modular_response.status_code == 200

    unknown = client.post(
        f"/api/chats/{session_id}/message",
        json={"content": "Найди мероприятия", "rag_type": "unknown"},
    )
    assert unknown.status_code == 422


def test_benchmark_template_upload_and_run(api):
    _, client, _ = api

    template = client.get("/api/benchmark/template").json()
    assert len(template) == 2
    assert {"query", "expected_event_ids"} <= set(template[0])

    # No benchmark loaded yet.
    assert client.post("/api/benchmark/run", json={"rag_type": "naive"}).status_code == 422

    benchmark = [
        {"query": "Порекомендуй мероприятие для юристов", "expected_event_ids": ["id-1"]},
        {"query": "Порекомендуй что-нибудь кроме темы с пожилыми", "expected_event_ids": []},
    ]
    upload = client.post(
        "/api/benchmark",
        files={
            "file": (
                "bench.json",
                json.dumps(benchmark, ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert upload.status_code == 200
    assert upload.json()["loaded"] is True
    assert upload.json()["total"] == 2

    invalid_upload = client.post(
        "/api/benchmark",
        files={
            "file": (
                "bad.json",
                json.dumps([{"query": ""}]).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert invalid_upload.status_code == 422

    unknown_run = client.post("/api/benchmark/run", json={"rag_type": "unknown"})
    assert unknown_run.status_code == 422

    start = client.post("/api/benchmark/run", json={"rag_type": "naive"})
    assert start.status_code == 200
    assert start.json()["status"] in {"running", "completed"}

    run = None
    for _ in range(100):
        run = client.get("/api/benchmark/run").json()
        if run["status"] != "running":
            break
        time.sleep(0.05)

    assert run is not None
    assert run["status"] == "completed"
    assert run["total"] == 2
    assert run["completed"] == 2
    assert len(run["results"]) == 2
    assert run["metrics"]["queries_total"] == 2
    assert run["metrics"]["micro_precision"] == 0.0
    assert run["metrics"]["total_embedding_tokens"] == 10
    assert run["metrics"]["avg_tokens_per_query"] == 5.0
    assert all(row["tokens"]["embedding_calls"] == 1 for row in run["results"])


def test_benchmark_run_counts_relevance_and_tokens(api):
    server, client, _ = api

    class StubPipeline:
        def run(self, query, history=None, top_k=5, usage=None, profile=None):
            if usage is not None:
                usage.llm_calls += 1
                usage.prompt_tokens += 10
                usage.completion_tokens += 5
                usage.total_tokens += 15
            events = ["id-1", "id-2"] if "1" in query else ["id-2"]
            return {
                "response": {"text": "ok", "events": events, "intent_detected": True},
                "token_usage": usage.to_dict() if usage else None,
            }

    server.rag_pipelines["naive"] = StubPipeline()

    benchmark = [
        {"query": "запрос 1", "expected_event_ids": ["id-1"], "excluded_event_ids": ["id-2"]},
        {"query": "запрос 2", "expected_event_ids": ["id-2"], "excluded_event_ids": ["id-1"]},
    ]
    upload = client.post(
        "/api/benchmark",
        files={
            "file": (
                "bench.json",
                json.dumps(benchmark, ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert upload.status_code == 200

    client.post("/api/benchmark/run", json={"rag_type": "naive"})
    run = None
    for _ in range(100):
        run = client.get("/api/benchmark/run").json()
        if run["status"] != "running":
            break
        time.sleep(0.05)

    assert run["status"] == "completed"
    metrics = run["metrics"]
    assert metrics["total_predicted_ids"] == 3
    assert metrics["total_relevant_ids"] == 2
    assert metrics["total_irrelevant_ids"] == 1
    assert metrics["micro_precision"] == round(2 / 3, 4)
    assert metrics["total_tokens"] == 30
    assert metrics["avg_tokens_per_query"] == 15.0
    assert run["results"][0]["relevant_event_ids"] == ["id-1"]
    assert run["results"][0]["irrelevant_event_ids"] == ["id-2"]


def test_benchmark_csv_export_after_run(api):
    server, client, _ = api

    class StubPipeline:
        def run(self, query, history=None, top_k=5, usage=None, profile=None):
            if usage is not None:
                usage.llm_calls += 1
                usage.prompt_tokens += 10
                usage.total_tokens += 10
            return {
                "response": {"text": "отчёт", "events": ["id-1"], "intent_detected": True},
                "token_usage": usage.to_dict() if usage else None,
            }

    server.rag_pipelines["naive"] = StubPipeline()

    benchmark = [{"query": "запрос 1", "expected_event_ids": ["id-1"]}]
    upload = client.post(
        "/api/benchmark",
        files={
            "file": (
                "bench.json",
                json.dumps(benchmark, ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert upload.status_code == 200

    # No run results yet.
    assert client.get("/api/benchmark/csv").status_code == 409

    client.post("/api/benchmark/run", json={"rag_type": "naive"})
    run = None
    for _ in range(100):
        run = client.get("/api/benchmark/run").json()
        if run["status"] != "running":
            break
        time.sleep(0.05)

    assert run["status"] == "completed"

    csv_response = client.get("/api/benchmark/csv")
    assert csv_response.status_code == 200
    assert "text/csv" in csv_response.headers["content-type"]
    assert csv_response.headers.get("content-disposition", "").startswith("attachment;")

    text = csv_response.text
    assert text.startswith("\ufeffrag_type,index,query,")
    assert text.startswith(
        "\ufeffrag_type,index,query,expected_event_ids,excluded_event_ids,predicted_event_ids,"
    )
    assert "naive,1,запрос 1" in text
    assert "id-1" in text
    # tokens: total 10, prompt 10, completion 0, embedding 0, llm_calls 1, embedding 0
    assert "10,10,0,0,1,0" in text
    assert "отчёт" in text


def test_profile_get_and_put(api):
    _, client, _ = api

    assert client.get("/api/profile").json() == {"interests": [], "about": ""}

    updated = client.put(
        "/api/profile",
        json={
            "interests": ["tag_eco_1", "tag_soc_1"],
            "about": "  Люблю экологию и помогать людям  ",
        },
    )
    assert updated.status_code == 200
    assert updated.json() == {
        "interests": ["tag_eco_1", "tag_soc_1"],
        "about": "Люблю экологию и помогать людям",
    }
    assert client.get("/api/profile").json()["about"] == "Люблю экологию и помогать людям"

    invalid = client.put("/api/profile", json={"interests": ["bad_tag"], "about": ""})
    assert invalid.status_code == 422


def test_chat_answer_contains_event_cards(api):
    server, client, _ = api

    created = client.post("/api/events", json=_event_payload(title="Посадка деревьев"))
    assert created.status_code == 201
    event_id = created.json()["id"]

    class StubPipeline:
        def run(self, query, history=None, top_k=5, usage=None, profile=None):
            return {
                "response": {
                    "text": "Вот подходящее мероприятие",
                    "events": [event_id],
                    "intent_detected": True,
                },
                "token_usage": usage.to_dict() if usage else None,
            }

    server.rag_pipelines["modular"] = StubPipeline()

    session_id = client.post("/api/chats").json()["id"]
    response = client.post(
        f"/api/chats/{session_id}/message",
        json={"content": "Найди мероприятие", "rag_type": "modular"},
    )
    assert response.status_code == 200
    message = response.json()["messages"][-1]
    assert message["event_ids"] == [event_id]
    assert len(message["events"]) == 1
    card = message["events"][0]
    assert card["id"] == event_id
    assert card["title"] == "Посадка деревьев"
    assert card["location"] == "Парк"
    assert card["hours"] == 4
    assert card["tags"] == ["tag_eco_1"]
    assert card["deleted"] is False

    # Cards are reconstructed from stored event ids on reload.
    reloaded = client.get(f"/api/chats/{session_id}").json()
    assert reloaded["messages"][-1]["events"][0]["title"] == "Посадка деревьев"


def test_benchmark_store_cards_feedback_and_download(api):
    server, client, _ = api

    created_event = client.post("/api/events", json=_event_payload(title="Эко-суббота"))
    assert created_event.status_code == 201
    event_id = created_event.json()["id"]

    class StubPipeline:
        def run(self, query, history=None, top_k=5, usage=None, profile=None):
            if usage is not None:
                usage.llm_calls += 1
                usage.total_tokens += 3
            return {
                "response": {"text": "ok", "events": [event_id], "intent_detected": True},
                "token_usage": usage.to_dict() if usage else None,
            }

    server.rag_pipelines["naive"] = StubPipeline()

    benchmark = [{"query": "q1", "expected_event_ids": [], "excluded_event_ids": []}]
    upload = client.post(
        "/api/benchmarks",
        files={
            "file": (
                "bench.json",
                json.dumps(benchmark, ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        },
        data={"name": "Мой бенчмарк"},
    )
    assert upload.status_code == 201
    benchmark_id = upload.json()["id"]

    listed = client.get("/api/benchmarks").json()
    assert len(listed) == 1
    assert listed[0]["name"] == "Мой бенчмарк"
    assert listed[0]["active"] is True

    client.post("/api/benchmark/run", json={"rag_type": "naive"})
    run = None
    for _ in range(100):
        run = client.get("/api/benchmark/run").json()
        if run["status"] != "running":
            break
        time.sleep(0.05)
    assert run["status"] == "completed"
    card = run["results"][0]["events"][0]
    assert card["id"] == event_id
    assert card["title"] == "Эко-суббота"
    assert card["verdict"] == "unknown"

    liked = client.post(
        f"/api/benchmarks/{benchmark_id}/feedback",
        json={"case_index": 1, "event_id": event_id, "label": "like"},
    )
    assert liked.status_code == 200
    assert event_id in liked.json()["case"]["expected_event_ids"]

    run_after_like = client.get("/api/benchmark/run").json()
    assert run_after_like["results"][0]["events"][0]["verdict"] == "relevant"
    assert run_after_like["results"][0]["relevant_event_ids"] == [event_id]
    assert run_after_like["metrics"]["micro_precision"] == 1.0

    download = client.get(f"/api/benchmarks/{benchmark_id}/download")
    assert download.status_code == 200
    assert download.json()[0]["expected_event_ids"] == [event_id]

    disliked = client.post(
        f"/api/benchmarks/{benchmark_id}/feedback",
        json={"case_index": 1, "event_id": event_id, "label": "dislike"},
    )
    assert disliked.status_code == 200
    assert disliked.json()["case"]["expected_event_ids"] == []
    assert disliked.json()["case"]["excluded_event_ids"] == [event_id]

    # Multiple benchmarks: create second, select first, delete second
    second = client.post(
        "/api/benchmarks",
        files={
            "file": (
                "second.json",
                json.dumps([{"query": "q2"}], ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        },
        data={"name": "Второй"},
    )
    assert second.status_code == 201
    second_id = second.json()["id"]
    assert len(client.get("/api/benchmarks").json()) == 2

    select = client.post(f"/api/benchmarks/{benchmark_id}/select")
    assert select.status_code == 200
    assert client.get("/api/benchmark").json()["id"] == benchmark_id

    assert client.delete(f"/api/benchmarks/{second_id}").status_code == 200
    assert len(client.get("/api/benchmarks").json()) == 1


def test_startup_sync_only_missing_events(api):
    server, _, fake_vector_store = api
    from event_store.models import Event

    first = server.store.create(Event(title="Первый", tags=["tag_eco_1"]))
    second = server.store.create(Event(title="Второй", tags=["tag_soc_1"]))
    fake_vector_store.points[first.id] = {
        "vector": [0.1],
        "payload": first.vector_payload(),
    }

    synced, skipped = server._sync_events_to_vector_db()

    assert synced == 1
    assert skipped == 1
    assert first.id in fake_vector_store.points
    assert second.id in fake_vector_store.points
