"""
Volunteer RAG Experimental Stand — API Server.

FastAPI server providing:
- CRUD for events (vectorized on create/update)
- Vector similarity search via Qdrant
- Intent classification (GigaChat)
- Web interface (single-page HTML)
- Batch import from JSON + template download
- AI chat with session history and selectable RAG pipeline (naive / modular)
- Benchmark lab: template upload, background runs, per-query tokens and metrics
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from benchmark import (
    BENCHMARK_TEMPLATE,
    Benchmark,
    BenchmarkError,
    BenchmarkRunner,
    BenchmarkStore,
    apply_case_feedback,
    benchmark_results_to_csv,
    parse_benchmark_cases,
)
from chat_store.models import ChatMessage, ChatSession
from chat_store.store import ChatStore
from event_store.embedding_client import EmbeddingClient
from event_store.models import Event, EventBase
from event_store.storage import EventStore
from event_store.vector_store import QdrantVectorStore
from profile_store import ProfileStore, UserProfile
from rag_system.naive_pipeline import NaiveRagPipeline
from rag_system.pipeline import RagPipeline
from rag_system.pipeline_v2 import RagPipelineV2
from rag_system.pipeline_v3 import RagPipelineV3
from rag_system.registry import RAG_TYPE_INFO
from shared.llm_client import TokenUsage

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
profile_store = ProfileStore(data_path=os.path.join(data_dir, "profile_data.json"))

# RAG pipelines — selectable mechanisms, shared across all requests
rag_pipelines = {
    "modular": RagPipeline(
        api_key=os.getenv("CLOUD_API_KEY"),
        qdrant_url=os.getenv("QDRANT_URL"),
        event_store=store,
        embedding_client=embedding_client,
        vector_store=vector_db,
    ),
    "modular_v2": RagPipelineV2(
        api_key=os.getenv("CLOUD_API_KEY"),
        qdrant_url=os.getenv("QDRANT_URL"),
        event_store=store,
        embedding_client=embedding_client,
        vector_store=vector_db,
    ),
    "modular_v3": RagPipelineV3(
        api_key=os.getenv("CLOUD_API_KEY"),
        qdrant_url=os.getenv("QDRANT_URL"),
        event_store=store,
        embedding_client=embedding_client,
        vector_store=vector_db,
    ),
    "naive": NaiveRagPipeline(
        api_key=os.getenv("CLOUD_API_KEY"),
        qdrant_url=os.getenv("QDRANT_URL"),
        embedding_client=embedding_client,
        vector_store=vector_db,
    ),
}

# Backward-compatible alias
rag_pipeline = rag_pipelines["modular"]

# Persistent benchmark store and runner
benchmark_store = BenchmarkStore(
    data_path=os.path.join(data_dir, "benchmarks_data.json"),
    state_path=os.path.join(data_dir, "benchmark_state.json"),
)

# Benchmark runner — uses the same pipeline instances and the current user profile
benchmark_runner = BenchmarkRunner(
    rag_pipelines,
    profile_provider=profile_store.prompt_profile,
)

_active_benchmark = benchmark_store.get_active()
if _active_benchmark is not None:
    benchmark_runner.load(
        _active_benchmark.cases,
        name=_active_benchmark.name,
        benchmark_id=_active_benchmark.id,
    )


# ---------------------------------------------------------------------------
# Helpers — vectorization
# ---------------------------------------------------------------------------

def _vectorize_event(event: Event) -> Optional[List[float]]:
    """Vectorize an event and upsert it into Qdrant. Returns the vector."""
    vector = embedding_client.embed(event.text_for_embedding())
    if vector is not None:
        vector_db.upsert(
            doc_id=event.id,
            vector=vector,
            metadata=event.vector_payload(),
        )
    else:
        logger.warning("Could not embed event %s, skipping vector sync.", event.id)
    return vector


def _sync_events_to_vector_db() -> tuple[int, int]:
    """Vectorize only events that have no point in Qdrant yet."""
    events = store.get_all()
    if not events:
        logger.info("No events to sync on startup.")
        return 0, 0

    indexed_ids = vector_db.existing_ids([event.id for event in events])
    pending = [event for event in events if event.id not in indexed_ids]
    skipped = len(events) - len(pending)

    if not pending:
        logger.info("Startup sync: all %d events already indexed, nothing to do.", len(events))
        return 0, skipped

    synced = sum(1 for event in pending if _vectorize_event(event) is not None)
    logger.info(
        "Startup sync complete: %d/%d events vectorized (%d already indexed)",
        synced,
        len(events),
        skipped,
    )
    return synced, skipped


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """On startup: init Qdrant collection, then vectorize events missing in Qdrant."""
    logger.info("=== Startup: initializing vector DB ===")
    vector_db.init_collection()
    _sync_events_to_vector_db()

    yield


app = FastAPI(
    title="Volunteer RAG Experimental Stand",
    version="0.1.0",
    lifespan=lifespan,
)

# Mount static files for web UI
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# Pydantic schemas for request bodies
# ---------------------------------------------------------------------------

class EventCreate(EventBase):
    """Request body for creating an event."""


class EventUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=10000)
    date_time: Optional[datetime] = None
    location: Optional[str] = Field(default=None, max_length=500)
    hours: Optional[int] = Field(default=None, ge=0)
    participation_limit: Optional[int] = Field(default=None, ge=1)
    participation_count: Optional[int] = Field(default=None, ge=0)
    tags: Optional[List[str]] = None


# Fields that affect the embedding text; changing them requires re-vectorization.
VECTOR_FIELDS = {"title", "description", "location", "tags"}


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
    event = Event(**body.model_dump())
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
    """Update an event and re-vectorize if searchable content changed."""
    event = store.get(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")

    updates = body.model_dump(exclude_unset=True)
    if not updates:
        return {"id": event_id, "message": "No changes"}

    # Validate the merged result so partial updates keep the event consistent
    # (e.g. tags still contain at least one valid tag).
    try:
        validated = Event.model_validate({**event.to_dict(), **updates})
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    updated = store.update(event_id, validated.model_dump(exclude={"id"}))

    if updated is not None and any(key in VECTOR_FIELDS for key in updates):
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
        "embedding": "enabled" if embedding_client.is_available else "disabled",
    }


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def web_ui():
    return FileResponse(str(static_dir / "index.html"))


# ---------------------------------------------------------------------------
# Sample data — shared by seed and batch import template
# ---------------------------------------------------------------------------

SAMPLE_EVENTS = [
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

# Import template: the first three samples with every field exposed.
TEMPLATE_DATA = [
    {**sample, "participation_count": 0}
    for sample in SAMPLE_EVENTS[:3]
]


@app.post("/api/seed", status_code=201)
def seed_data():
    """Seed with sample events if store is empty."""
    if store.count() > 0:
        return {"message": f"Store already has {store.count()} events, skipping seed."}

    for data in SAMPLE_EVENTS:
        event = Event.from_dict(data)
        store.create(event)
        _vectorize_event(event)

    return {"message": f"Seeded {len(SAMPLE_EVENTS)} events", "count": len(SAMPLE_EVENTS)}


# ---------------------------------------------------------------------------
# Batch import from JSON
# ---------------------------------------------------------------------------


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
    existing_titles = {e.title for e in store.get_all()}

    for i, item in enumerate(data):
        try:
            event = Event.from_dict(item)
        except Exception as exc:
            errors.append({"row": i + 1, "error": str(exc)})
            continue

        # Check for duplicate title (simple dedup)
        if event.title in existing_titles:
            skipped += 1
            continue

        store.create(event)
        _vectorize_event(event)
        existing_titles.add(event.title)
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
# User profile
# ---------------------------------------------------------------------------

class ProfileUpdate(BaseModel):
    interests: List[str] = Field(default_factory=list)
    about: str = Field(default="", max_length=4000)


@app.get("/api/profile", response_model=dict)
def get_profile():
    """Return the current user profile (interests + about)."""
    return profile_store.get().to_dict()


@app.put("/api/profile", response_model=dict)
def update_profile(body: ProfileUpdate):
    """Update user profile used by modular RAG query rewriting."""
    try:
        profile = UserProfile(**body.model_dump())
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return profile_store.update(profile).to_dict()


# ---------------------------------------------------------------------------
# RAG selection & Benchmark lab
# ---------------------------------------------------------------------------

class BenchmarkRunRequest(BaseModel):
    rag_type: str = Field(default="modular_v2")


class BenchmarkFeedbackRequest(BaseModel):
    case_index: int = Field(ge=1)
    event_id: str = Field(min_length=1)
    label: Literal["like", "dislike"]


def _benchmark_summary(benchmark: Benchmark) -> dict:
    return {
        "id": benchmark.id,
        "name": benchmark.name,
        "total": len(benchmark.cases),
        "created_at": benchmark.created_at.isoformat(),
        "updated_at": benchmark.updated_at.isoformat(),
        "active": benchmark.id == benchmark_store.get_active_id(),
    }


def _read_benchmark_upload(file: UploadFile, name: Optional[str]):
    try:
        content = file.file.read()
        data = json.loads(content.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to read file: {exc}")

    try:
        cases, errors = parse_benchmark_cases(data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if errors:
        raise HTTPException(
            status_code=422,
            detail={"message": "Invalid benchmark rows", "errors": errors[:20]},
        )
    if not cases:
        raise HTTPException(status_code=422, detail="Benchmark must contain at least one case")

    bench_name = (name or file.filename or "benchmark").strip()[:200] or "benchmark"
    return bench_name, cases


def _ensure_benchmark_idle() -> None:
    if benchmark_runner.run_snapshot()["status"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Cannot modify benchmark selection while a run is in progress",
        )


def _create_benchmark(file: UploadFile, name: Optional[str]) -> Benchmark:
    _ensure_benchmark_idle()
    bench_name, cases = _read_benchmark_upload(file, name)
    return benchmark_store.create_benchmark(bench_name, cases)


def _activate_benchmark(benchmark: Benchmark) -> dict:
    _ensure_benchmark_idle()
    if benchmark_store.set_active(benchmark.id) is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    try:
        snapshot = benchmark_runner.load(
            benchmark.cases,
            name=benchmark.name,
            benchmark_id=benchmark.id,
        )
    except BenchmarkError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    return {**snapshot, "active": True}


def _benchmark_download_response(benchmark: Benchmark) -> JSONResponse:
    payload = [case.model_dump() for case in benchmark.cases]
    filename = f"benchmark_{benchmark.id[:8]}.json"
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/rag-types", response_model=List[dict])
def list_rag_types():
    """List selectable RAG pipelines (naive, modular, modular_v2)."""
    return RAG_TYPE_INFO


@app.get("/api/benchmark/template")
def download_benchmark_template():
    """Download a JSON template for the benchmark dataset."""
    return JSONResponse(content=BENCHMARK_TEMPLATE)


@app.get("/api/benchmarks", response_model=List[dict])
def list_benchmarks():
    """List all stored benchmarks (with active flag)."""
    return [_benchmark_summary(item) for item in benchmark_store.list_benchmarks()]


@app.post("/api/benchmarks", response_model=dict, status_code=201)
def create_benchmark(file: UploadFile = File(...), name: Optional[str] = Form(None)):
    """Create a new persistent benchmark from a JSON file and make it active."""
    benchmark = _create_benchmark(file, name)
    return _activate_benchmark(benchmark)


@app.get("/api/benchmarks/{benchmark_id}", response_model=dict)
def get_benchmark_by_id(benchmark_id: str):
    """Return a stored benchmark with all cases."""
    benchmark = benchmark_store.get_benchmark(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    data = _benchmark_summary(benchmark)
    data["cases"] = [case.model_dump() for case in benchmark.cases]
    return data


@app.post("/api/benchmarks/{benchmark_id}/select", response_model=dict)
def select_benchmark(benchmark_id: str):
    """Select a stored benchmark as active (loads it into the runner)."""
    benchmark = benchmark_store.get_benchmark(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return _activate_benchmark(benchmark)


@app.delete("/api/benchmarks/{benchmark_id}", response_model=dict)
def delete_benchmark(benchmark_id: str):
    """Delete a stored benchmark; clears active benchmark if needed."""
    benchmark = benchmark_store.get_benchmark(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    was_active = benchmark_store.get_active_id() == benchmark_id
    if was_active:
        _ensure_benchmark_idle()
    benchmark_store.delete_benchmark(benchmark_id)
    if was_active:
        try:
            benchmark_runner.load([], name=None, benchmark_id=None)
        except BenchmarkError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc))
    return {"message": "Benchmark deleted", "id": benchmark_id}


@app.get("/api/benchmark/download")
def download_active_benchmark():
    """Download the active benchmark dataset (corrected with feedback)."""
    benchmark = benchmark_store.get_active()
    if benchmark is None:
        raise HTTPException(status_code=404, detail="Benchmark not loaded")
    return _benchmark_download_response(benchmark)


@app.get("/api/benchmarks/{benchmark_id}/download")
def download_benchmark_by_id(benchmark_id: str):
    """Download a stored benchmark dataset JSON (upload-compatible format)."""
    benchmark = benchmark_store.get_benchmark(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return _benchmark_download_response(benchmark)


@app.post("/api/benchmarks/{benchmark_id}/feedback", response_model=dict)
def benchmark_feedback(benchmark_id: str, body: BenchmarkFeedbackRequest):
    """Like/dislike an event card for a benchmark case.

    like -> add event id to expected_event_ids; dislike -> to excluded_event_ids.
    """
    benchmark = benchmark_store.get_benchmark(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    if not (1 <= body.case_index <= len(benchmark.cases)):
        raise HTTPException(status_code=422, detail="case_index out of range")

    active_id = benchmark_store.get_active_id()
    if active_id == benchmark_id and benchmark_runner.run_snapshot()["status"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Cannot update benchmark while a run is in progress",
        )

    cases = list(benchmark.cases)
    try:
        cases[body.case_index - 1] = apply_case_feedback(
            cases[body.case_index - 1],
            body.event_id,
            body.label,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    updated = benchmark_store.update_cases(benchmark_id, cases)
    if updated is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")

    if active_id == benchmark_id:
        try:
            benchmark_runner.update_cases(
                updated.cases,
                name=updated.name,
                benchmark_id=updated.id,
            )
        except BenchmarkError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc))

    return {
        "benchmark_id": benchmark_id,
        "case_index": body.case_index,
        "case": updated.cases[body.case_index - 1].model_dump(),
    }


@app.post("/api/benchmark", response_model=dict)
def upload_benchmark(file: UploadFile = File(...), name: Optional[str] = Form(None)):
    """Create a benchmark from JSON and activate it (backward-compatible endpoint)."""
    benchmark = _create_benchmark(file, name)
    return _activate_benchmark(benchmark)


@app.get("/api/benchmark", response_model=dict)
def get_benchmark():
    """Return the currently active benchmark dataset."""
    return benchmark_runner.benchmark_snapshot()


@app.get("/api/benchmark/run", response_model=dict)
def get_benchmark_run():
    """Return benchmark run progress, metrics and per-row results with event cards."""
    return _enrich_run_snapshot(benchmark_runner.run_snapshot())


@app.get("/api/benchmark/csv")
def download_benchmark_csv():
    """Download current benchmark run results as a CSV report.

    Disabled (409) until at least one benchmark row is available after a run.
    """
    snapshot = benchmark_runner.run_snapshot()
    results = snapshot.get("results") or []
    if not results:
        raise HTTPException(status_code=409, detail="No benchmark results to export")

    csv_text = benchmark_results_to_csv(results, snapshot.get("rag_type"))
    return Response(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="benchmark_report.csv"'},
    )


@app.post("/api/benchmark/run", response_model=dict)
def start_benchmark_run(body: BenchmarkRunRequest):
    """Start a background benchmark run for the selected RAG pipeline."""
    if body.rag_type not in rag_pipelines:
        raise HTTPException(status_code=422, detail=f"Unknown rag_type: {body.rag_type}")
    try:
        return benchmark_runner.start(body.rag_type)
    except BenchmarkError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


# ---------------------------------------------------------------------------
# Chat API
# ---------------------------------------------------------------------------

class ChatMessageRequest(BaseModel):
    session_id: Optional[str] = None
    content: str
    rag_type: str = "modular_v2"


class ChatMessageResponse(BaseModel):
    session_id: str
    title: str
    messages: List[dict]


def _get_session_or_404(session_id: str) -> ChatSession:
    """Fetch a chat session or raise 404."""
    session = chat_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return session


def _event_card(event: Event) -> dict:
    """Event fields needed to render a mini-card in a chat answer."""
    return {
        "id": event.id,
        "title": event.title,
        "description": event.description,
        "date_time": event.date_time.isoformat() if event.date_time else None,
        "location": event.location,
        "hours": event.hours,
        "participation_limit": event.participation_limit,
        "participation_count": event.participation_count,
        "tags": event.tags,
        "deleted": False,
    }


def _missing_event_card(event_id: str) -> dict:
    return {
        "id": event_id,
        "title": "Мероприятие недоступно",
        "description": "",
        "date_time": None,
        "location": "",
        "hours": 0,
        "participation_limit": 0,
        "participation_count": 0,
        "tags": [],
        "deleted": True,
    }


def _event_card_or_stub(event_id: str) -> dict:
    event = store.get(event_id)
    if event is not None:
        return _event_card(event)
    return _missing_event_card(event_id)


def _benchmark_event_card(
    event_id: str,
    expected_set: set,
    excluded_set: set,
) -> dict:
    card = _event_card_or_stub(event_id)
    card["event_id"] = event_id
    if event_id in expected_set:
        verdict = "relevant"
    elif event_id in excluded_set:
        verdict = "irrelevant"
    else:
        verdict = "unknown"
    card["verdict"] = verdict
    card["in_expected"] = event_id in expected_set
    card["in_excluded"] = event_id in excluded_set
    return card


def _enrich_run_snapshot(snapshot: dict) -> dict:
    """Attach event cards (with current benchmark verdict) to predicted ids."""
    enriched = dict(snapshot)
    rows = []
    for row in snapshot.get("results", []):
        item = dict(row)
        expected_set = set(item.get("expected_event_ids") or [])
        excluded_set = set(item.get("excluded_event_ids") or [])
        item["events"] = [
            _benchmark_event_card(event_id, expected_set, excluded_set)
            for event_id in (item.get("predicted_event_ids") or [])
        ]
        rows.append(item)
    enriched["results"] = rows
    return enriched


def _chat_message_dict(message: ChatMessage) -> dict:
    """Serialize a chat message and enrich recommended event ids with card data."""
    data = message.to_dict()
    data["events"] = [_event_card_or_stub(event_id) for event_id in message.event_ids]
    return data


def _chat_response(session: ChatSession) -> ChatMessageResponse:
    """Serialize a chat session for API responses."""
    return ChatMessageResponse(
        session_id=session.id,
        title=session.title,
        messages=[_chat_message_dict(m) for m in session.messages],
    )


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
    return _chat_response(_get_session_or_404(session_id))


@app.post("/api/chats/{session_id}/message", response_model=ChatMessageResponse)
def send_message(session_id: str, body: ChatMessageRequest):
    """Send a message to a chat session. Returns AI response from selected RAG pipeline."""
    session = _get_session_or_404(session_id)
    pipeline = rag_pipelines.get(body.rag_type)
    if pipeline is None:
        raise HTTPException(status_code=422, detail=f"Unknown rag_type: {body.rag_type}")

    # History is everything said before this new user message.
    history = [(m.role, m.content) for m in session.messages]
    chat_store.add_message(session_id, "user", body.content)

    tracker = TokenUsage()
    usage_payload = tracker.to_dict()
    event_ids: List[str] = []
    profile = profile_store.prompt_profile()
    try:
        result = pipeline.run(
            query=body.content,
            history=history,
            top_k=5,
            usage=tracker,
            profile=profile,
        )
        response_payload = result.get("response") or {}
        ai_text = response_payload.get("text", "")
        raw_event_ids = response_payload.get("events") or []
        event_ids = [
            str(item).strip()
            for item in raw_event_ids
            if isinstance(item, str) and item.strip()
        ]
        usage_payload = result.get("token_usage") or tracker.to_dict()
    except Exception:
        logger.exception("RAG pipeline (%s) failed, using fallback", body.rag_type)
        ai_text = f"Получил ваш вопрос: «{body.content[:100]}»\n\n(Ошибка при обработке — проверьте логи)"
        usage_payload = tracker.to_dict()
        event_ids = []

    # Store AI response with per-request token usage and recommended event ids
    chat_store.add_message(
        session_id,
        "assistant",
        ai_text,
        usage=usage_payload,
        event_ids=event_ids,
    )
    return _chat_response(_get_session_or_404(session_id))


@app.delete("/api/chats/{session_id}")
def delete_chat(session_id: str):
    """Delete a chat session."""
    if not chat_store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Chat session not found")
    return {"message": "Chat deleted"}
