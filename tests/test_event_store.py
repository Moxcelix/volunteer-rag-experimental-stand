"""Tests for event/chat models and JSON-backed stores."""

import pytest
from pydantic import ValidationError

from chat_store.models import ChatSession
from chat_store.store import ChatStore
from event_store.models import Event
from event_store.storage import EventStore


def _event(**overrides) -> Event:
    data = {
        "title": "Посадка деревьев",
        "description": "desc",
        "location": "Парк",
        "hours": 3,
        "participation_limit": 10,
        "tags": ["tag_eco_1"],
    }
    data.update(overrides)
    return Event.from_dict(data)


def test_event_to_dict_and_from_dict_roundtrip():
    event = _event(date_time="2026-04-15T10:00:00")

    data = event.to_dict()
    assert data["date_time"] == "2026-04-15T10:00:00"

    restored = Event.from_dict(data)
    assert restored.id == event.id
    assert restored.date_time == event.date_time


def test_event_from_dict_does_not_mutate_input():
    data = {"title": "T", "date_time": "2026-04-15T10:00:00", "tags": ["tag_eco_1"]}

    Event.from_dict(data)

    assert isinstance(data["date_time"], str)


def test_event_tags_validation():
    with pytest.raises(ValidationError):
        Event(title="T", tags=[])
    with pytest.raises(ValidationError):
        Event(title="T", tags=["unknown_tag"])

    event = Event(title="T", tags=["tag_eco_1", "tag_eco_1", "tag_soc_1"])
    assert event.tags == ["tag_eco_1", "tag_soc_1"]


def test_event_vector_payload():
    event = _event()

    payload = event.vector_payload()

    assert set(payload) == {"event_id", "title", "description", "tags", "location"}
    assert payload["event_id"] == event.id


def test_event_store_crud_and_persistence(tmp_path):
    path = tmp_path / "events.json"
    store = EventStore(str(path))

    event = store.create(_event())
    assert store.get(event.id) is not None
    assert store.count() == 1

    updated = store.update(event.id, {"title": "Новое название", "hours": 7})
    assert updated.title == "Новое название"
    assert updated.hours == 7

    reloaded = EventStore(str(path))
    assert reloaded.get(event.id).title == "Новое название"

    assert reloaded.delete(event.id) is True
    assert reloaded.delete(event.id) is False
    assert EventStore(str(path)).count() == 0


def test_chat_store_messages_and_persistence(tmp_path):
    path = tmp_path / "chats.json"
    store = ChatStore(str(path))

    session = store.create_session()
    assert session.title == "Новый чат"

    store.add_message(session.id, "user", "Привет")
    store.add_message(session.id, "assistant", "Здравствуйте", usage={"total_tokens": 12})
    assert session.title == "Привет"

    reloaded = ChatStore(str(path))
    loaded = reloaded.get_session(session.id)
    assert [m.content for m in loaded.messages] == ["Привет", "Здравствуйте"]
    assert loaded.messages[0].role == "user"
    assert loaded.messages[0].usage is None
    assert loaded.messages[1].usage == {"total_tokens": 12}

    assert reloaded.delete_session(session.id) is True
    assert reloaded.delete_session("missing") is False


def test_qdrant_existing_ids_filters_known_points():
    from event_store.vector_store import QdrantVectorStore

    class StubClient:
        def retrieve(self, collection_name, ids, with_payload, with_vectors):
            return [type("Point", (), {"id": ids[0]})()]

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store._client = StubClient()

    assert store.existing_ids(["a", "b"]) == {"a"}
    assert store.existing_ids([]) == set()


def test_qdrant_search_builds_match_any_filter_for_tag_list():
    from event_store.vector_store import QdrantVectorStore

    captured = {}

    class StubClient:
        def query_points(self, **kwargs):
            captured.update(kwargs)
            return type("Response", (), {"points": []})()

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store._client = StubClient()

    store.search([0.1], top_k=3, filters={"tags": ["tag_eco_1", "tag_soc_1"]})

    query_filter = captured["query_filter"]
    assert query_filter is not None
    assert len(query_filter.must) == 1
    condition = query_filter.must[0]
    assert condition.key == "tags"
    assert list(condition.match.any) == ["tag_eco_1", "tag_soc_1"]

    store.search([0.1], filters={"tags": []})
    assert captured["query_filter"] is None


def test_chat_session_from_dict_does_not_mutate_input():
    session = ChatSession()
    data = session.to_dict()

    ChatSession.from_dict(data)

    assert isinstance(data["created_at"], str)
    assert isinstance(data["messages"], list)
