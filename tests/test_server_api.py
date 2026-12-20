"""Smoke tests for the FastAPI server (offline: fake vector store, no API key)."""

import importlib
import json
import sys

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
    monkeypatch.setattr(
        server.rag_pipeline.retriever.qdrant,
        "_vector_store",
        fake_vector_store,
    )
    monkeypatch.setattr(server.embedding_client, "embed", lambda text: [0.1, 0.2])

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

    chats = client.get("/api/chats").json()
    assert chats[0]["message_count"] == 2

    assert client.delete(f"/api/chats/{session_id}").status_code == 200
    assert client.get(f"/api/chats/{session_id}").status_code == 404
