# Intent Classifier Module

## Обзор

Модуль классификации пользовательских намерений для волонтёрской RAG-системы.
Анализирует запрос пользователя (или реплику диалога) и возвращает структурированный
JSON-объект `CompositeUserIntent` — многомерный вектор признаков, определяющий:

- Отношение запроса к предметной области (in-scope / out-of-scope)
- Целевые сущности (мероприятия, проекты, статьи, профиль)
- Коммуникативную цель (рекомендация, обзор, разъяснение, запись)
- Наличие фильтров, исключений и неявных предпочтений
- Зависимость от истории диалога и данных профиля

## Архитектура

```
intent_classifier/
├── __init__.py        # Публичный API модуля
├── __main__.py        # Entry-point для python -m
├── intent.py          # Pydantic-модели (CompositeUserIntent)
├── classifier.py      # GigaChatIntentClassifier — обёртка над GigaChat через cloud.ru (OpenAI SDK)
└── cli.py             # CLI-интерфейс
```

**Схема вызова:**
```
classifier (OpenAI SDK) ──HTTP──> foundation-models.api.cloud.ru/v1 ──> GigaChat-4-708B-A41
```

## Установка

```bash
pip install -r requirements.txt
```

## Использование

### Python API

```python
from intent_classifier import GigaChatIntentClassifier

classifier = GigaChatIntentClassifier(
    model_name="GigaChat/GigaChat-4-708B-A41",  # по умолчанию
    temperature=0.0,
)

# Одиночный запрос
result = classifier.classify("Найди мероприятия в Москве")
print(result.intent.to_json())

# Диалоговая сессия
history = [
    ("user", "Покажи мероприятия в Москве"),
    ("assistant", "Вот список: ..."),
]
result = classifier.classify("А в Питере?", history)
```

### CLI

```bash
# Одиночный запрос
python -m intent_classifier single "Найди мероприятия в Москве"

# С историей диалога
python -m intent_classifier single "А в Питере?" \
  --history "user:Покажи мероприятия в Москве" \
           "assistant:Вот список: ..."

# Пакетный прогон
python -m intent_classifier batch tests/data/batch_queries.json

# С кастомной температурой
python -m intent_classifier single "query" --temperature 0.0
```

## Переменные окружения

| Переменная | Описание | Обязательна |
|---|---|---|
| `CLOUD_API_KEY` | Единый API-key с cloud.ru для LLM и Embedding | Да |

## API Endpoint

Модель вызывается через OpenAI-совместимый API cloud.ru:

- **Base URL:** `https://foundation-models.api.cloud.ru/v1`
- **Модель по умолчанию:** `GigaChat/GigaChat-4-708B-A41`
- **Получение ключа:** зарегистрироваться на [platform.cloud.ru](https://platform.cloud.ru), создать API-key в разделе "Ключи"

## Контейнеризация

```bash
docker build -t intent-classifier .
docker run -e GIGACHAT_TOKEN=$GIGACHAT_TOKEN intent-classifier single "query"
```

## Тесты

```bash
pytest tests/ -v
```

## Структура CompositeUserIntent

```json
{
  "is_in_scope": true,
  "target_entities": ["event", "project"],
  "action_types": ["recommend"],
  "constraints": {
    "has_explicit_filters": true,
    "has_exclusions": false,
    "has_implicit_preferences": true
  },
  "context_dependencies": {
    "requires_dialogue_history": true,
    "requires_user_profile": false
  }
}
```

## Текущий статус

- [x] Pydantic-модель CompositeUserIntent
- [x] GigaChatIntentClassifier (OpenAI SDK → cloud.ru)
- [x] Mock-режим без credentials
- [x] CLI-интерфейс (single + batch)
- [x] Пакетные тесты
- [x] Dockerfile
- [x] Документация
- [x] Миграция с GigaChat SDK → OpenAI SDK (cloud.ru)

## Миграция с GigaChat SDK → OpenAI SDK

| Было | Стало |
|---|---|
| `gigachat>=3.0.0` | `openai>=1.0.0` |
| `GigaChat(credentials=token, scope=...)` | `OpenAI(api_key=token, base_url=".../v1")` |
| `client.chat(messages=..., model=...)` | `client.chat.completions.create(model=..., messages=...)` |
| `chat.choices[0].message.content` | `response.choices[0].message.content` |

## Следующие шаги

1. Интеграция с основным RAG-конвейером
2. Поддержка кастомных промптов через конфиг
3. Кэширование результатов классификации
4. A/B-бенчмарк точности классификатора

---

# Event Store Module

## Обзор

Модуль хранения и векторизации мероприятий волонтёрской платформы. Включает:
- Pydantic-модель Event с валидацией полей
- In-memory хранилище с JSON-persistence
- **Qdrant** — production векторная БД с cosine similarity search
- Embedding-клиент для cloud.ru (GigaChat embedding-модель)
- Автоматическую векторизацию при create/update событий
- **Синхронизацию при старте** — при запуске приложения все события из JSON индексируются в Qdrant

## Архитектура

```
event_store/
├── __init__.py          # Публичный API модуля
├── models.py            # Pydantic-модель Event
├── storage.py           # EventStore — in-memory + JSON persistence
├── vector_store.py      # QdrantVectorStore — production vector DB
└── embedding_client.py  # EmbeddingClient — обёртка над cloud.ru embedding API

static/
└── index.html           # Веб-интерфейс (FastAPI + HTML CRUD)
```

**Схема векторизации:**
```
Event (title + description + location + tags)
       ↓ text_for_embedding()
EmbeddingClient (cloud.ru) → vector[float]
       ↓
Qdrant (cosine similarity, persistent storage)
```

**Схема запуска:**
```
1. Qdrant стартует в отдельном контейнере
2. Приложение подключается к Qdrant, создаёт коллекцию если нет
3. Все события из JSON загружаются в память
4. Каждое событие векторизуется и upsertится в Qdrant
5. При create/update/delete — синхронная векторизация/удаление
```

## API Endpoints

### CRUD Events

| Method | Path | Description |
|---|---|---|
| POST | `/api/events` | Create event + vectorize |
| GET | `/api/events` | List all events |
| GET | `/api/events/{id}` | Get single event |
| PUT | `/api/events/{id}` | Update event + re-vectorize |
| DELETE | `/api/events/{id}` | Delete event + remove from vector DB |

### Vector Search

| Method | Path | Description |
|---|---|---|
| POST | `/api/search` | Semantic search (query + top_k) |

### Health & Utils

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Stats: events_count, qdrant_points, embedding status |
| POST | `/api/seed` | Seed sample data |
| GET | `/` | Web UI |

## Переменные окружения

| Переменная | Описание | Обязательна |
|---|---|---|
| `CLOUD_API_KEY` | Единый API-key с cloud.ru для LLM и Embedding | Да |

## Embedding Model

- **Base URL:** `https://foundation-models.api.cloud.ru/v1`
- **Модель:** `ai-sage/Giga-Embeddings-instruct-3B`
- **Получение ключа:** platform.cloud.ru → "Ключи"

## Запуск

### Локально

```bash
pip install -r requirements.txt
# Запустить Qdrant отдельно (или использовать docker-compose)
docker run -p 6333:6333 qdrant/qdrant:latest
export CLOUD_API_KEY=your_token
uvicorn server:app --reload
```

### Docker Compose

```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

  volunteer-rag:
    build: .
    ports:
      - "8000:8000"
    environment:
      - CLOUD_API_KEY=${CLOUD_API_KEY}
      - QDRANT_URL=http://qdrant:6333
    depends_on:
      - qdrant
```

Открыть `http://localhost:8000` — веб-интерфейс с CRUD.

## Qdrant

- **Коллекция:** `events`
- **Расстояние:** Cosine
- **Размер вектора:** 2048 (GigaChat embedding-320M)
- **Payload:** title, tags, location

### Жизненный цикл индекса

1. **Старт приложения** → `init_collection()` — создаёт коллекцию если не существует
2. **Синхронизация** → все события из JSON векторизуются и upsertятся в Qdrant
3. **Create** → событие сохраняется в JSON + векторизуется и upsertится в Qdrant
4. **Update** → если изменились searchable поля → old vector удалён, новый upsert
5. **Delete** → событие удалено из JSON и из Qdrant

## Структура Event

```json
{
  "id": "uuid-string",
  "title": "Посадка деревьев в парке",
  "description": "Поможем посадить 200 деревьев...",
  "date_time": "2026-04-15T10:00:00",
  "location": "Парк Горького, главная аллея",
  "hours": 4,
  "participation_limit": 30,
  "participation_count": 12,
  "tags": ["tag_eco_1"]
}
```

### Валидация тегов

Допустимые значения: `tag_eco_1`, `tag_soc_1`, `tag_evn_1`, `tag_int_1`, `tag_don_1`.
Минимум один тег обязателен.

## Векторизация

Текст для эмбеддинга формируется из полей: `title + description + location + tag_labels`.

### Жизненный цикл индекса в Qdrant

1. **Старт приложения** → коллекция `events` создаётся если не существует, все события из JSON векторизуются
2. **Create** → новое событие сохраняется в JSON + векторизуется и upsertится в Qdrant
3. **Update** → если изменились searchable поля (title/description/location/tags) → старый вектор удалён, новый upsert
4. **Delete** → событие удалено из JSON и из Qdrant

Если embedding-клиент не инициализирован, CRUD-операции работают, но поиск недоступен.

---

# RAG System Module

## Обзор

Модульная RAG-система для волонтёрской платформы. Реализует полный конвейер от запроса пользователя до ответа.

## Архитектура

```
rag_system/
├── __init__.py              # Публичный API: RagPipeline, RagResponse
├── pipeline.py              # RagPipeline — оркестратор всего конвейера
├── schemas.py               # RagResponse — схема ответа (text + events)
├── intent_analyzer.py       # IntentAnalysis — анализ намерения → действия
├── query_rewriter.py        # QueryRewriter — переписывание запроса
├── retriever.py             # Retriever — поиск по Qdrant + mock stores
└── response_generator.py    # ResponseGenerator — генерация ответа через LLM
```

**Схема конвейера:**
```
User Query
    ↓
IntentClassifier (intent_classifier) → CompositeUserIntent
    ↓
IntentAnalyzer → IntentAnalysis (needs_rewrite, search_targets)
    ↓ (если needs_rewrite)
QueryRewriter → Rewritten Query
    ↓
Retriever
    ├── QdrantRetriever → events (cosine similarity)
    ├── MockStore → articles (всегда пусто)
    └── MockStore → projects (всегда пусто)
    ↓
ResponseGenerator → LLM → RagResponse {text, events, intent_detected}
```

## Компоненты

### 1. IntentClassifier (const)

Используется как константа — не переписывается. Принимает query + history, возвращает `CompositeUserIntent`.

### 2. IntentAnalyzer

Анализирует `CompositeUserIntent` и определяет:
- `needs_query_rewrite` — нужно ли переписывать запрос
- `rewrite_reason` — причина (implicit_preferences, recommend_with_exclusions, dialogue_history_required)
- `search_targets` — какие хранилища искать (events, articles, projects)
- `is_oos` — out-of-scope запрос

### 3. QueryRewriter

Переписывает запрос через LLM:
- **implicit_preferences** → добавляет неявные предпочтения из контекста
- **recommend_with_exclusions** → формулирует негативные ограничения
- **dialogue_history_required** → разрешает анафору ("эти", "первое")

### 4. Retriever

Координирует поиск по нескольким хранилищам:
- **Qdrant** — поиск событий по cosine similarity
- **MockStore (articles)** — всегда возвращает "ничего не найдено"
- **MockStore (projects)** — всегда возвращает "ничего не найдено"

### 5. ResponseGenerator

Формирует финальный ответ через LLM:
- Системный промпт с правилами генерации
- Контекст из retrieved документов
- Возвращает JSON: `{"text": "...", "events": [...], "intent_detected": true}`
- Fallback при недоступности LLM

## RagResponse Schema

```json
{
  "text": "По вашему запросу найдено 3 мероприятия...",
  "events": ["uuid-1", "uuid-2"],
  "intent_detected": true
}
```

- `text` — ответ пользователю
- `events` — event_id из результатов поиска, одобренные LLM
- `intent_detected` — подтверждение распознавания намерения

## Использование

```python
from rag_system import RagPipeline
from intent_classifier import GigaChatIntentClassifier

# Создать классификатор (константа)
classifier = GigaChatIntentClassifier(access_token="...")

# Создать пайплайн
pipeline = RagPipeline(
    api_key="...",
    qdrant_url="http://qdrant:6333",
    event_store=store,
    embedding_client=embedding_client,
    intent_classifier=classifier,
)

# Запустить
result = pipeline.run(
    query="Найди экологические мероприятия в Москве",
    history=[("user", "Привет"), ("assistant", "Здравствуйте!")],
    top_k=5,
)

print(result["response"]["text"])
print(result["response"]["events"])
```

## Интеграция с чатом

Chat endpoint (`/api/chats/{id}/message`) автоматически:
1. Собирает историю из сессии
2. Запускает RAG pipeline
3. Сохраняет ответ от LLM в историю
4. Возвращает обновлённую сессию

## Текущий статус

- [x] IntentClassifier (const)
- [x] IntentAnalyzer — анализ намерения → действия
- [x] QueryRewriter — переписывание запроса
- [x] Retriever — Qdrant + mock stores
- [x] ResponseGenerator — LLM → JSON response
- [x] RagPipeline — оркестратор
- [x] Интеграция с чатом
- [x] Dockerfile

## Следующие шаги

1. Подключение реальной LLM для генерации ответа
2. Реализация mock stores (articles, projects) с тестовыми данными
3. Добавление метрик (latency, token count, relevance score)
4. A/B тестирование разных конфигураций RAG
