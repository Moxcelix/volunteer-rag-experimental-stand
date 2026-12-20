"""
Volunteer RAG Experimental Stand — API Server.

FastAPI server providing:
- CRUD for events (vectorized on create/update)
- Vector similarity search via Qdrant
- Intent classification (GigaChat)
- Web interface (single-page HTML)
- Batch import from JSON + template download
- AI chat with session history
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chat_store.models import ChatMessage, ChatSession
from chat_store.store import ChatStore
from event_store.embedding_client import EmbeddingClient
from event_store.models import Event, TAG_LABELS, VALID_TAGS
from event_store.storage import EventStore
from event_store.vector_store import QdrantVectorStore
from intent_classifier.classifier import GigaChatIntentClassifier
from rag_system.pipeline import RagPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global singletons
# ---------------------------------------------------------------------------

data_dir = os.getenv("DATA_DIR", "/app/data")
Path(data_dir).mkdir(parents=True, exist_ok=True)

store = EventStore(data_path=os.path.join(data_dir, "events_data.json"))
vector_db = QdrantVectorStore(url=os.getenv("QDRANT_URL"))
embedding_client = EmbeddingClient()
chat_store = ChatStore(data_path=os.path.join(data_dir, "chats_data.json"))

# RAG pipeline — single instance shared across all requests
rag_pipeline = RagPipeline(
    api_key=os.getenv("CLOUD_API_KEY"),
    qdrant_url=os.getenv("QDRANT_URL"),
    event_store=store,
    embedding_client=embedding_client,
)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Volunteer RAG Experimental Stand",
    version="0.1.0",
)

# Mount static files for web UI
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# Startup — init Qdrant collection + vectorize all events
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_sync():
    """On startup: init Qdrant collection, then vectorize all events."""
    logger.info("=== Startup: initializing vector DB ===")
    vector_db.init_collection()

    events = store.get_all()
    if not events:
        logger.info("No events to sync on startup.")
        return

    synced = 0
    for event in events:
        text = event.text_for_embedding()
        vector = embedding_client.embed(text)
        if vector is not None:
            vector_db.upsert(
                doc_id=event.id,
                vector=vector,
                metadata={
                    "event_id": event.id,
                    "title": event.title,
                    "description": event.description,
                    "tags": event.tags,
                    "location": event.location,
                }
            )
            synced += 1
        else:
            logger.warning("Could not embed event %s, skipping vector sync.", event.id)

    logger.info("Startup sync complete: %d/%d events vectorized", synced, len(events))


# ---------------------------------------------------------------------------
# Helpers — vectorize on create/update
# ---------------------------------------------------------------------------

def _vectorize_event(event: Event) -> Optional[List[float]]:
    """Vectorize an event and upsert into Qdrant. Returns the vector."""
    text = event.text_for_embedding()
    vector = embedding_client.embed(text)
    if vector is not None:
        vector_db.upsert(
            doc_id=event.id,
            vector=vector,
            metadata={
                "event_id": event.id,
                "title": event.title,
                "description": event.description,
                "tags": event.tags,
                "location": event.location,
            }
        )
    return vector


# ---------------------------------------------------------------------------
# Pydantic schemas for request bodies
# ---------------------------------------------------------------------------

class EventCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=10000)
    date_time: Optional[str] = None
    location: str = Field(default="", max_length=500)
    hours: int = Field(ge=0, default=0)
    participation_limit: int = Field(ge=1, default=10)
    participation_count: int = Field(ge=0, default=0)
    tags: List[str] = Field(default_factory=list)


class EventUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    date_time: Optional[str] = None
    location: Optional[str] = None
    hours: Optional[int] = None
    participation_limit: Optional[int] = None
    participation_count: Optional[int] = None
    tags: Optional[List[str]] = None


class VectorSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


class VectorSearchResult(BaseModel):
    event_id: str
    title: str
    location: str
    score: float
    tags: List[str]


# ---------------------------------------------------------------------------
# Event CRUD
# ---------------------------------------------------------------------------

@app.post("/api/events", response_model=dict, status_code=201)
def create_event(body: EventCreate):
    """Create a new event and vectorize it."""
    try:
        event = Event(**body.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    store.create(event)
    _vectorize_event(event)
    return {"id": event.id, "message": "Event created and vectorized"}


@app.get("/api/events", response_model=dict)
def list_events(page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=100)):
    """List all events with pagination."""
    all_events = store.get_all()
    total = len(all_events)
    start = (page - 1) * page_size
    end = start + page_size
    page_events = all_events[start:end]
    
    return {
        "items": [e.to_dict() for e in page_events],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


@app.get("/api/events/{event_id}", response_model=dict)
def get_event(event_id: str):
    """Get a single event by id."""
    event = store.get(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return event.to_dict()


@app.put("/api/events/{event_id}", response_model=dict)
def update_event(event_id: str, body: EventUpdate):
    """Update an event and re-vectorize if content changed."""
    event = store.get(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")

    updates = body.model_dump(exclude_unset=True)
    if not updates:
        return {"id": event_id, "message": "No changes"}

    if "date_time" in updates and isinstance(updates["date_time"], str):
        updates["date_time"] = datetime.fromisoformat(
            updates["date_time"].replace("Z", "+00:00")
        )


    # Check if vectorization is needed
    needs_revectorize = any(k in ("title", "description", "location", "tags") for k in updates)

    updated = store.update(event_id, updates)
    if updated is None:
        raise HTTPException(status_code=404, detail="Event not found")

    if needs_revectorize:
        _vectorize_event(updated)

    return {"id": event_id, "message": "Event updated"}


@app.delete("/api/events/{event_id}", response_model=dict)
def delete_event(event_id: str):
    """Delete an event and remove from Qdrant."""
    if not store.delete(event_id):
        raise HTTPException(status_code=404, detail="Event not found")
    vector_db.delete(event_id)
    return {"id": event_id, "message": "Event deleted"}


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------

@app.post("/api/search", response_model=List[VectorSearchResult])
def search_events(body: VectorSearchRequest):
    """Search events by semantic similarity via Qdrant."""
    vector = embedding_client.embed(body.query)
    if vector is None:
        raise HTTPException(status_code=503, detail="Embedding service unavailable")

    results = vector_db.search(vector, top_k=body.top_k)
    output = []
    for score, payload in results:
        event = store.get(payload.get("event_id", ""))
        if event:
            output.append(VectorSearchResult(
                event_id=event.id,
                title=payload.get("title", event.title),
                location=event.location,
                score=round(score, 4),
                tags=payload.get("tags", event.tags),
            ))
    return output


# ---------------------------------------------------------------------------
# Health & stats
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    qdrant_count = 0
    try:
        qdrant_count = vector_db.count()
    except Exception:
        pass

    return {
        "status": "ok",
        "events_count": store.count(),
        "qdrant_points": qdrant_count,
        "embedding": "enabled" if embedding_client._client else "disabled",
    }


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def web_ui():
    return FileResponse(str(static_dir / "index.html"))


# ---------------------------------------------------------------------------
# Seed sample data
# ---------------------------------------------------------------------------

@app.post("/api/seed", status_code=201)
def seed_data():
    """Seed with sample events if store is empty."""
    if store.count() > 0:
        return {"message": f"Store already has {store.count()} events, skipping seed."}

    samples = [
        {
            "title": "Посадка деревьев в парке",
            "description": "Поможем посадить 200 деревьев в городском парке. Работаем в команде с лесниками, учимся уходу за молодыми деревьями.",
            "date_time": "2026-04-15T10:00:00",
            "location": "Парк Горького, главная аллея",
            "hours": 4,
            "participation_limit": 30,
            "tags": ["tag_eco_1"],
        },
        {
            "title": "Помощь в организации городского фестиваля",
            "description": "Принимаем волонтёров для помощи на городском фестивале еды. Расстановка зон, регистрация гостей, навигация.",
            "date_time": "2026-05-01T09:00:00",
            "location": "Центральная площадь, г. Москва",
            "hours": 8,
            "participation_limit": 50,
            "tags": ["tag_evn_1"],
        },
        {
            "title": "Обучение детей программированию",
            "description": "Проводим бесплатный курс по основам программирования для детей 10-14 лет. Нужны волонтёры с опытом в Python или Scratch.",
            "location": "Библиотека им. Ленина, ауд. 301",
            "date_time": "2026-04-20T14:00:00",
            "hours": 3,
            "participation_limit": 10,
            "tags": ["tag_int_1"],
        },
        {
            "title": "Раздача продуктов в продовольственном банке",
            "description": "Помощь в сортировке и упаковке продуктовых наборов для семей в трудной жизненной ситуации.",
            "location": "Склад Продпродовольственного банка, ул. Ленина 42",
            "hours": 5,
            "participation_limit": 20,
            "tags": ["tag_soc_1"],
        },
    ]

    created = 0
    for data in samples:
        event = Event.from_dict(data)
        store.create(event)
        _vectorize_event(event)
        created += 1

    return {"message": f"Seeded {created} events", "count": created}


# ---------------------------------------------------------------------------
# Batch import from JSON
# ---------------------------------------------------------------------------

TEMPLATE_DATA = [
    {
        "title": "Посадка деревьев в парке",
        "description": "Поможем посадить 200 деревьев в городском парке. Работаем в команде с лесниками, учимся уходу за молодыми деревьями.",
        "date_time": "2026-04-15T10:00:00",
        "location": "Парк Горького, главная аллея",
        "hours": 4,
        "participation_limit": 30,
        "participation_count": 0,
        "tags": ["tag_eco_1"],
    },
    {
        "title": "Помощь в организации городского фестиваля",
        "description": "Принимаем волонтёров для помощи на городском фестивале еды. Расстановка зон, регистрация гостей, навигация.",
        "date_time": "2026-05-01T09:00:00",
        "location": "Центральная площадь, г. Москва",
        "hours": 8,
        "participation_limit": 50,
        "participation_count": 0,
        "tags": ["tag_evn_1"],
    },
    {
        "title": "Обучение детей программированию",
        "description": "Проводим бесплатный курс по основам программирования для детей 10-14 лет. Нужны волонтёры с опытом в Python или Scratch.",
        "date_time": "2026-04-20T14:00:00",
        "location": "Библиотека им. Ленина, ауд. 301",
        "hours": 3,
        "participation_limit": 10,
        "participation_count": 0,
        "tags": ["tag_int_1"],
    },
]


@app.get("/api/template")
def download_template():
    """Download a JSON template for batch import."""
    return JSONResponse(content=TEMPLATE_DATA)


@app.post("/api/import", response_model=dict)
def batch_import(file: UploadFile = File(...)):
    """
    Import events from a JSON file.
    The file must contain an array of event objects matching the template schema.
    Returns summary: created, skipped (duplicates), errors.
    """
    try:
        content = file.file.read()
        data = json.loads(content.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to read file: {exc}")

    if not isinstance(data, list):
        raise HTTPException(
            status_code=422,
            detail="JSON must be an array of event objects",
        )

    created = 0
    skipped = 0
    errors = []

    for i, item in enumerate(data):
        try:
            event = Event.from_dict(item)
        except Exception as exc:
            errors.append({"row": i + 1, "error": str(exc)})
            continue

        # Check for duplicate title (simple dedup)
        existing = [e for e in store.get_all() if e.title == event.title]
        if existing:
            skipped += 1
            continue

        store.create(event)
        _vectorize_event(event)
        created += 1

    result = {
        "created": created,
        "skipped": skipped,
        "errors": len(errors),
        "error_details": errors[:10],  # first 10 errors
    }

    logger.info(
        "Batch import: created=%d, skipped=%d, errors=%d",
        created, skipped, len(errors),
    )
    return result


# ---------------------------------------------------------------------------
# Chat API
# ---------------------------------------------------------------------------

class ChatMessageRequest(BaseModel):
    session_id: Optional[str] = None
    content: str


class ChatMessageResponse(BaseModel):
    session_id: str
    title: str
    messages: List[dict]


def _generate_placeholder_response(user_message: str) -> str:
    """Placeholder AI response. Later replaced with LLM integration."""
    return f"Получил ваш вопрос: «{user_message[:100]}{'...' if len(user_message) > 100 else ''}»\n\n(Здесь будет ответ от LLM после интеграции)"


@app.post("/api/chats", response_model=dict, status_code=201)
def create_chat():
    """Create a new chat session."""
    session = chat_store.create_session()
    return {"id": session.id, "title": session.title}


@app.get("/api/chats", response_model=List[dict])
def list_chats():
    """List all chat sessions."""
    return [
        {
            "id": s.id,
            "title": s.title,
            "message_count": len(s.messages),
            "updated_at": s.updated_at.isoformat(),
        }
        for s in chat_store.get_all()
    ]


@app.get("/api/chats/{session_id}", response_model=ChatMessageResponse)
def get_chat(session_id: str):
    """Get a chat session with all messages."""
    session = chat_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return ChatMessageResponse(
        session_id=session.id,
        title=session.title,
        messages=[m.to_dict() for m in session.messages],
    )


@app.post("/api/chats/{session_id}/message", response_model=ChatMessageResponse)
def send_message(session_id: str, body: ChatMessageRequest):
    """Send a message to a chat session. Returns AI response from RAG pipeline."""
    session = chat_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")

    # Store user message
    chat_store.add_message(session_id, "user", body.content)

    # Build history from session messages (excluding the user message we just added)
    history = [
        (m.role, m.content) for m in session.messages[:-1]
    ]

    # Run RAG pipeline
    try:
        result = rag_pipeline.run(
            query=body.content,
            history=history,
            top_k=5,
        )
        ai_text = result["response"]["text"]
    except Exception:
        logger.exception("RAG pipeline failed, using fallback")
        ai_text = f"Получил ваш вопрос: «{body.content[:100]}»\n\n(Ошибка при обработке — проверьте логи)"

    # Store AI response
    session = chat_store.add_message(session_id, "assistant", ai_text)

    return ChatMessageResponse(
        session_id=session.id,
        title=session.title,
        messages=[m.to_dict() for m in session.messages],
    )


@app.delete("/api/chats/{session_id}")
def delete_chat(session_id: str):
    """Delete a chat session."""
    if not chat_store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Chat session not found")
    return {"message": "Chat deleted"}
