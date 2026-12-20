# Volunteer RAG Experimental Stand — Детальная архитектура

> Документ описывает **текущее** состояние кодовой базы: модули, зависимости, потоки данных,
> контракты, хранилища, сценарии деградации и развёртывание. Источник истины — код в репозитории.

## 1. Назначение и границы системы

Экспериментальный стенд для волонтёрской платформы, объединяющий:

- **CRUD мероприятий (событий)** с персистентностью в JSON и семантической индексацией в Qdrant;
- **семантический поиск** мероприятий по embedding-векторам (cloud.ru, Giga-Embeddings);
- **классификацию намерения** пользователя (GigaChat через OpenAI-совместимый API cloud.ru);
- **RAG-конвейер**: классификация намерения → анализ → (переписывание запроса) → поиск → генерация ответа LLM;
- **ИИ-чат** с историей диалога (сессии и сообщения в JSON);
- **веб-интерфейс** (single-page `static/index.html`) для управления событиями, поиска, импорта и чата;
- **пакетную загрузку** событий из JSON и seed демо-данных.

Вне границ системы: аутентификация/авторизация, биллинг, реальные хранилища статей/проектов
(сейчас это `MockStore`), очереди задач, миграции БД.

## 2. Компонентная архитектура

```mermaid
flowchart LR
    Browser["Browser<br/>static/index.html (SPA)"]

    subgraph API["FastAPI server.py"]
        Router["HTTP endpoints<br/>events / search / seed / import / chats / health"]
        Lifecycle["lifespan<br/>init Qdrant + sync events"]
        Vectorize["_vectorize_event()"]
    end

    subgraph EventDomain["event_store"]
        EventModel["Event / EventBase"]
        EventStore["EventStore<br/>(JSON-персистентность)"]
        VectorStore["QdrantVectorStore"]
        Embedding["EmbeddingClient"]
    end

    subgraph ChatDomain["chat_store"]
        ChatModels["ChatSession / ChatMessage"]
        ChatStore["ChatStore<br/>(JSON-персистентность)"]
    end

    subgraph Rag["rag_system"]
        Pipeline["RagPipeline"]
        Analyzer["IntentAnalyzer"]
        Rewriter["QueryRewriter"]
        Retriever["Retriever"]
        Generator["ResponseGenerator"]
    end

    subgraph Intent["intent_classifier"]
        Classifier["GigaChatIntentClassifier"]
        IntentModel["CompositeUserIntent"]
        CLI["CLI (python -m intent_classifier)"]
    end

    subgraph Shared["shared"]
        LLM["llm_client<br/>build_cloud_client / chat_completion"]
        TextUtils["text_utils<br/>strip_code_fences / format_dialogue_history"]
        JsonStore["JsonFileStore"]
    end

    Qdrant[("Qdrant<br/>collection: events")]
    Cloud[("cloud.ru<br/>LLM + Embeddings")]
    Files[("DATA_DIR/*.json<br/>events_data.json<br/>chats_data.json")]

    Browser <-->|"HTTP / JSON + multipart"| Router
    Router --> EventStore
    Router --> VectorStore
    Router --> Embedding
    Router --> ChatStore
    Router --> Pipeline
    Lifecycle --> VectorStore
    Lifecycle --> EventStore
    Vectorize --> Embedding
    Vectorize --> VectorStore

    EventStore -.-> JsonStore
    ChatStore -.-> JsonStore
    EventStore --> Files
    ChatStore --> Files

    VectorStore --> Qdrant
    Embedding --> Cloud

    Pipeline --> Classifier
    Pipeline --> Analyzer
    Pipeline --> Rewriter
    Pipeline --> Retriever
    Pipeline --> Generator

    Classifier --> IntentModel
    Classifier --> LLM
    Rewriter --> LLM
    Generator --> LLM
    Classifier --> TextUtils
    Pipeline --> TextUtils
    Analyzer --> IntentModel

    Retriever --> VectorStore
    Retriever --> EventStore
    CLI --> Classifier
```

## 3. Структура репозитория

```text
volunteer-rag-experimental-stand/
├── server.py                      # FastAPI: CRUD, поиск, seed/import, чат, UI, lifespan
├── static/
│   └── index.html                 # SPA: события + чат (HTML/CSS/JS в одном файле)
├── shared/                        # Общая инфраструктура
│   ├── llm_client.py              # Фабрика OpenAI-совместимого клиента, chat_completion, модели
│   ├── text_utils.py              # strip_code_fences, format_dialogue_history
│   └── json_store.py              # JsonFileStore[T] — JSON-персистентность для pydantic-моделей
├── event_store/                   # Домен мероприятий
│   ├── models.py                  # EventBase, Event, VALID_TAGS, TAG_LABELS
│   ├── storage.py                 # EventStore(JsonFileStore[Event])
│   ├── embedding_client.py        # EmbeddingClient (cloud.ru embeddings)
│   └── vector_store.py            # QdrantVectorStore (collection "events")
├── chat_store/                    # Домен чатов
│   ├── models.py                  # ChatMessage, ChatSession, DEFAULT_CHAT_TITLE
│   └── store.py                   # ChatStore(JsonFileStore[ChatSession])
├── intent_classifier/             # Классификатор намерения
│   ├── intent.py                  # CompositeUserIntent и вложенные модели
│   ├── classifier.py              # GigaChatIntentClassifier + промпты
│   ├── cli.py                     # CLI: single / batch
│   └── __main__.py                # python -m intent_classifier
├── rag_system/                    # RAG-конвейер
│   ├── pipeline.py                # RagPipeline — оркестратор
│   ├── intent_analyzer.py         # IntentAnalysis, analyze_intent
│   ├── query_rewriter.py          # QueryRewriter
│   ├── retriever.py               # Retriever, QdrantRetriever, MockStore, EventStoreRetriever
│   ├── response_generator.py      # ResponseGenerator + промпты + fallback
│   └── schemas.py                 # RagResponse (text, events, intent_detected)
├── tests/                         # pytest: intent, classifier, shared, stores, RAG, API-смоук
├── specs/                         # Спецификации (этот файл + intent-classifier.md)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## 4. Модули и ответственность

| Модуль / класс | Ответственность | Ключевые методы |
|---|---|---|
| `shared/llm_client.py` | Единая точка создания OpenAI-совместимого клиента cloud.ru и вызова chat completion | `build_cloud_client(api_key, component)`, `chat_completion(client, system_prompt, user_prompt, model, temperature, max_tokens)` |
| `shared/text_utils.py` | Текстовые утилиты для LLM-компонентов | `strip_code_fences(raw)`, `format_dialogue_history(history)` |
| `shared/json_store.py` | Базовый in-memory стор pydantic-моделей с сохранением в JSON-файл | `_load`, `_save`, `get_by_id`, `get_all`, `count` |
| `event_store/models.py` | Модель мероприятия, валидация тегов, текст для эмбеддинга, payload для Qdrant | `EventBase`, `Event.to_dict/from_dict`, `text_for_embedding`, `vector_payload` |
| `event_store/storage.py` | CRUD мероприятий поверх `JsonFileStore[Event]` | `create`, `get`, `update`, `delete` (+ унаследованные `get_all`, `count`) |
| `event_store/embedding_client.py` | Получение embedding-вектора через cloud.ru | `embed`, `embed_batch`, `is_available` |
| `event_store/vector_store.py` | Работа с Qdrant: коллекция, upsert, delete, поиск, count | `init_collection`, `upsert`, `delete`, `search`, `count` |
| `chat_store/models.py` | Модели чата | `ChatMessage`, `ChatSession`, `DEFAULT_CHAT_TITLE` |
| `chat_store/store.py` | Сессии и сообщения чата, авто-заголовок | `create_session`, `get_session`, `add_message`, `delete_session` |
| `intent_classifier/intent.py` | Контракт результата классификации | `CompositeUserIntent`, `IntentConstraints`, `ContextDependencies`, `IntentClassificationResult` |
| `intent_classifier/classifier.py` | Классификация намерения через LLM; mock-режим | `classify(query, history)`, `classify_batch(queries, histories)` |
| `intent_classifier/cli.py` | CLI для одиночной/пакетной классификации | `single`, `batch` |
| `rag_system/intent_analyzer.py` | Преобразование `CompositeUserIntent` → действия пайплайна | `analyze_intent(intent) -> IntentAnalysis` |
| `rag_system/query_rewriter.py` | Переписывание запроса по причине из анализа | `rewrite(query, reason, context)` |
| `rag_system/retriever.py` | Поиск по сторам и нормализация документов | `Retriever.search(...)`, `QdrantRetriever.search(...)`, `MockStore.search(...)`, `EventStoreRetriever.search_by_id(...)` |
| `rag_system/response_generator.py` | Генерация JSON-ответа LLM + fallback | `generate(query, retrieved_docs, target_entities, action_types)`, `_parse_response`, `_fallback_response` |
| `rag_system/pipeline.py` | Оркестрация всего RAG-конвейера | `RagPipeline.run(query, history, top_k)` |
| `server.py` | HTTP API, синглтоны, lifespan, статика, seed/import | эндпоинты `/api/*`, `_vectorize_event`, `lifespan` |
| `static/index.html` | Веб-интерфейс: события, поиск, импорт, чат | `api()`, `loadEvents()`, `switchTab()`, `sendMessage()`, `renderTagInputs()` |

### Граф зависимостей модулей

```mermaid
flowchart BT
    shared["shared"]
    event_store["event_store"]
    chat_store["chat_store"]
    intent_classifier["intent_classifier"]
    rag_system["rag_system"]
    server["server.py"]
    static["static/index.html"]

    event_store --> shared
    chat_store --> shared
    intent_classifier --> shared
    rag_system --> shared
    rag_system --> intent_classifier
    rag_system --> event_store
    server --> event_store
    server --> chat_store
    server --> rag_system
    static -. "HTTP API" .-> server
```

Направление стрелки: «зависит от». Циклов нет; `shared` не зависит от доменных модулей.

## 5. RAG-конвейер

### 5.1 Последовательность обработки сообщения чата

```mermaid
sequenceDiagram
    autonumber
    participant UI as Browser
    participant API as FastAPI server.py
    participant CS as ChatStore
    participant RP as RagPipeline
    participant CL as IntentClassifier
    participant IA as IntentAnalyzer
    participant QR as QueryRewriter
    participant EMB as EmbeddingClient
    participant RET as Retriever
    participant QD as Qdrant
    participant RG as ResponseGenerator
    participant LLM as cloud.ru LLM

    UI->>API: POST /api/chats/{id}/message {content}
    API->>CS: get_session(id) (404 если нет)
    API->>API: history = [(role, content) из session.messages]
    API->>CS: add_message(id, "user", content)
    API->>RP: run(query=content, history=history, top_k=5)

    RP->>CL: classify(query, history)
    alt есть CLOUD_API_KEY
        CL->>LLM: chat.completions.create(system + user prompt)
        LLM-->>CL: JSON намерения
        CL->>CL: strip_code_fences + CompositeUserIntent.from_json
    else ключа нет (mock mode)
        CL-->>RP: is_in_scope=false, raw_response="{}"
    end
    CL-->>RP: IntentClassificationResult

    RP->>IA: analyze_intent(intent)
    IA-->>RP: IntentAnalysis(targets, rewrite, is_oos)

    opt analysis.needs_query_rewrite
        RP->>QR: rewrite(query, reason, context=history)
        QR->>LLM: chat.completions.create (если клиент есть)
        LLM-->>QR: переписанный запрос / fallback на исходный
        QR-->>RP: rewritten_query
    end

    opt targets не пусты и embedding_client задан
        RP->>EMB: embed(rewritten_query)
        alt вектор получен
            RP->>RET: search(vector, text, targets, top_k)
            RET->>QD: query_points(collection="events", limit=top_k)
            QD-->>RET: hits (score, payload)
            RET-->>RP: [SearchResult(store_name, documents, query)]
        else embedding недоступен
            RP->>RP: warning, search_results=[]
        end
    end

    RP->>RG: generate(rewritten_query, all_docs, target_entities, action_types)
    alt LLM-клиент доступен
        RG->>LLM: chat.completions.create(system + user prompt)
        LLM-->>RG: JSON {text, events, intent_detected}
        RG->>RG: strip_code_fences + json.loads
    else клиент недоступен / ошибка
        RG->>RG: _fallback_response(query, docs)
    end
    RG-->>RP: dict ответа
    RP-->>API: {intent, analysis, rewritten_query, search_results, response}

    API->>CS: add_message(id, "assistant", response.text)
    API-->>UI: ChatMessageResponse {session_id, title, messages}
```

### 5.2 Шаги конвейера и контракты

**Шаг 1. Классификация намерения — `GigaChatIntentClassifier.classify`**

- Вход: `query: str`, `history: Sequence[tuple[str, str]] | None`.
- История форматируется `format_dialogue_history` и подставляется в `CLASSIFICATION_USER_TEMPLATE`.
- Модель по умолчанию — `DEFAULT_CHAT_MODEL = "GigaChat/GigaChat-4-708B-A41"`, температура настраивается (по умолчанию `0.0`), `max_tokens=2500`.
- Ответ LLM очищается от markdown-обёрток (`strip_code_fences`) и валидируется в `CompositeUserIntent`.
- **Mock-режим** (нет ключа или `openai`): возвращается
  `IntentClassificationResult(intent=CompositeUserIntent(is_in_scope=False, target_entities=[], action_types=[]), raw_response="{}", model_name=...)`.

Контракт `CompositeUserIntent`:

| Поле | Тип | Значения / смысл |
|---|---|---|
| `is_in_scope` | `bool` | Запрос в рамках волонтёрской платформы |
| `target_entities` | `list[Literal]` | `event`, `project`, `article`, `user_profile` |
| `action_types` | `list[Literal]` | `recommend`, `list_browse`, `explain_details`, `register_apply` |
| `constraints.has_explicit_filters` | `bool` | Явные фильтры (дата, город, возраст…) |
| `constraints.has_exclusions` | `bool` | Отрицания/исключения («кроме», «без»…) |
| `constraints.has_implicit_preferences` | `bool` | Неявные предпочтения из контекста |
| `context_dependencies.requires_dialogue_history` | `bool` | Нужна история (анафора, «эти», «первое») |
| `context_dependencies.requires_user_profile` | `bool` | Нужны данные профиля / рекомендация |

Вложенные модели используют `ConfigDict(extra="ignore")`; доступны `to_dict`, `to_json`, `from_json`, `from_dict`.

**Шаг 2. Анализ намерения — `analyze_intent`**

`IntentAnalysis` (dataclass): `intent`, `needs_query_rewrite`, `rewrite_reason`, `search_targets`; свойство
`is_oos = intent is not None and not intent.is_in_scope`.

Правила:

1. `is_in_scope == False` → ранний выход: `search_targets=[]`, rewrite не нужен, `is_oos=True`.
2. Маппинг `target_entities` → хранилища (`ENTITY_TO_STORE`) с дедупликацией:
   `event → events`, `article → articles`, `project → projects`; для `user_profile` стора нет.
3. Причина переписывания по приоритету:
   - `constraints.has_implicit_preferences` → `implicit_preferences`;
   - иначе `action_types == ["recommend"] and constraints.has_exclusions` → `recommend_with_exclusions`;
   - иначе `context_dependencies.requires_dialogue_history` → `dialogue_history_required`.

**Шаг 3. Переписывание запроса — `QueryRewriter.rewrite`**

- Вызывается только при `analysis.needs_query_rewrite`.
- `context` — отформатированная история диалога (или `None`).
- Промпт: system `SYSTEM_PROMPT` + user `reason / original_query / context`; `temperature=0.0`, `max_tokens=500`.
- Клиент недоступен → возвращается исходный `query`; ошибка LLM → логируется и возвращается исходный `query`.
- Пустой ответ LLM → `rewritten.strip() or query`.

**Шаг 4. Поиск — `Retriever`**

- Поиск выполняется, только если `analysis.search_targets` не пуст и передан `embedding_client`.
- Запрос эмбеддится: `EmbeddingClient.embed(rewritten_query)`; при `None` — warning и пустые результаты.
- `Retriever.search(query_vector, query_text, targets, top_k)` идёт по `self._stores`:
  `events → QdrantRetriever`, `articles → MockStore("articles")`, `projects → MockStore("projects")`.
  Неизвестный target логируется и пропускается. На каждый target возвращается
  `SearchResult(store_name, documents, query)`.

Нормализация документа (`QdrantRetriever.search` → `QdrantVectorStore.search`):

```json
{
  "event_id": "uuid события",
  "title": "…",
  "description": "…",
  "location": "…",
  "tags": ["tag_eco_1"],
  "score": 0.9123
}
```

`score` округляется до 4 знаков. `MockStore` всегда возвращает `[]`.
`EventStoreRetriever.search_by_id(event_id)` доступен для прямых lookup'ов по in-memory стору
(в основном потоке `RagPipeline` не используется).

**Шаг 5. Генерация ответа — `ResponseGenerator.generate`**

- Документы из всех `SearchResult` сплющиваются в один список; каждому добавляется ключ `store = store_name`.
- Контекст для промпта формируется `_build_context`: ID, название, место, описание (обрезка до 300 символов),
  теги, релевантность (`score`); при отсутствии документов — «Данные не найдены.».
- LLM: `temperature=0.0`, `max_tokens=2500`; system-промпт требует выбрать релевантные `event_id` и вернуть
  строго JSON. Ответ очищается `strip_code_fences`, парсится `json.loads`.
- Результат: `{"text": str, "events": list[str], "intent_detected": bool}` (значения по умолчанию:
  `"Ответ не сформирован"`, `[]`, `True`). При ошибке JSON-парсинга сырой текст становится `text`, `events=[]`.
- Fallback (клиент `None` или исключение LLM): если `len(docs) > 0` — текст «…найдено N документов…»,
  иначе — «…ничего не найдено…»; в обоих случаях `events=[]`, `intent_detected=True`.

### 5.3 Результат `RagPipeline.run`

Метод возвращает словарь (используется API и чатом; `server.py` читает `result["response"]["text"]`):

```json
{
  "intent": { "is_in_scope": true, "target_entities": ["event"], "action_types": ["recommend"], "constraints": {}, "context_dependencies": {} },
  "analysis": {
    "needs_query_rewrite": false,
    "rewrite_reason": "",
    "search_targets": ["events"],
    "is_oos": false
  },
  "rewritten_query": "исходный или переписанный запрос",
  "search_results": [
    { "store": "events", "count": 3, "documents": [ { "event_id": "…", "title": "…", "score": 0.91, "store": "events" } ] }
  ],
  "response": { "text": "…", "events": ["event_id"], "intent_detected": true }
}
```

Схема `rag_system/schemas.py::RagResponse` (`text`, `events`, `intent_detected`) описывает форму `response`;
`ResponseGenerator` возвращает plain-dict, приведённый к этой форме.

### 5.4 Сценарии деградации RAG

| Условие | Поведение |
|---|---|
| Нет `CLOUD_API_KEY` / `openai` | Классификатор → mock OOS; rewriter → исходный запрос; generator → fallback-текст; embedding → `None` (поиск в чате пропускается, `/api/search` → 503) |
| LLM упал на классификации | Исключение поднимается из `classify`; в чате `server.py` ловит Exception, логирует и сохраняет fallback-ответ «Ошибка при обработке…» |
| LLM упал на rewrite | Исключение перехватывается в `QueryRewriter`, возвращается исходный запрос |
| LLM упал на генерации | Исключение перехватывается в `ResponseGenerator`, возвращается `_fallback_response` |
| Embedding вернул `None` | Чат: retrieval пропускается, документов нет; `/api/search` → 503; создание/обновление события сохраняет событие без вектора (warning в лог) |
| Qdrant недоступен | `init_collection`/upsert/search бросают исключение наружу; `delete`/`count` в health — best-effort (ошибка логируется/игнорируется), `delete` возвращает `False` |
| Намерение OOS | `search_targets=[]`, поиск не выполняется, ответ формирует generator (LLM или fallback) |
| Некорректный JSON LLM | `_parse_response` возвращает сырой текст как `text`, `events=[]` |

## 6. Модель события и жизненный цикл индексации

### 6.1 `EventBase` / `Event`

| Поле | Тип | Ограничения / default |
|---|---|---|
| `id` (только `Event`) | `str` | UUID4, `default_factory` |
| `title` | `str` | `1..200`, обязательное |
| `description` | `str` | `0..10000`, default `""` |
| `date_time` | `Optional[datetime]` | default `None`; в JSON — ISO-строка |
| `location` | `str` | `0..500`, default `""` |
| `hours` | `int` | `>=0`, default `0` |
| `participation_limit` | `int` | `>=1`, default `10` |
| `participation_count` | `int` | `>=0`, default `0` |
| `tags` | `List[str]` | default `[]`, `validate_default=True`; минимум 1 тег, только из `VALID_TAGS`, дубликаты схлопываются с сохранением порядка |

`VALID_TAGS` / `TAG_LABELS`:

| Код | Человекочитаемое направление |
|---|---|
| `tag_eco_1` | Экологическое |
| `tag_soc_1` | Социальное |
| `tag_evn_1` | Событийное |
| `tag_int_1` | Интеллектуальное |
| `tag_don_1` | Донорское |

Преобразования:

- `Event.to_dict()` → `model_dump(mode="json")` (даты → ISO-строки), `Event.from_dict(data)` → `model_validate(dict(data))`
  (входной словарь не мутируется).
- `Event.text_for_embedding()` — структурированный текст для эмбеддинга:
  строки `Название: …`, `Описание: …`, `Место: …`, `Направления: <TAG_LABELS через запятую>`
  (пустые поля пропускаются, строки склеиваются `\n`).
- `Event.vector_payload()` — payload точки в Qdrant:
  `{"event_id", "title", "description", "tags", "location"}`.

API-схема `server.py::EventCreate` наследует `EventBase` (поля не дублируются).
`EventUpdate` — все поля `Optional` с теми же ограничениями; при `PUT` обновления накладываются на текущее
событие и полученная модель валидируется через `Event.model_validate` перед сохранением.

### 6.2 Жизненный цикл индекса в Qdrant

```mermaid
flowchart TD
    Start(["Startup lifespan"]) --> Init["vector_db.init_collection()"]
    Init --> HasEvents{"В EventStore есть события?"}
    HasEvents -- "нет" --> LogEmpty["log: no events to sync"]
    HasEvents -- "да" --> Loop["Для каждого события: _vectorize_event"]
    Loop --> Upsert["embed(text) -> vector_db.upsert(id, vector, payload)"]
    LogEmpty --> Ready(["Приложение готово"])
    Upsert --> Ready

    Create["POST /api/events"] --> SaveCreate["store.create(event)"] --> VecCreate["_vectorize_event(event)"]
    VecCreate --> Upsert

    Update["PUT /api/events/{id}"] --> Merge["validated = Event.model_validate(existing + updates)"]
    Merge --> SaveUpdate["store.update(id, validated)"]
    SaveUpdate --> Changed{"Изменены title/description/location/tags?"}
    Changed -- "да" --> VecUpdate["_vectorize_event(updated)"] --> Upsert
    Changed -- "нет" --> DoneUpdate(["Ответ 200"])

    Delete["DELETE /api/events/{id}"] --> SaveDelete["store.delete(id)"] --> VecDelete["vector_db.delete(id)"]
    VecDelete --> DoneDelete(["Ответ 200 (ошибка Qdrant логируется)"])
```

Особенности:

- **Идемпотентность upsert**: ID точки в Qdrant = `event.id`, поэтому повторная индексация заменяет старую точку.
- **Update** переиндексирует только при изменении searchable-полей (`VECTOR_FIELDS = {"title", "description", "location", "tags"}`).
- **Delete** удаляет из JSON и затем из Qdrant; при ошибке Qdrant `delete` логирует исключение и возвращает `False`,
  HTTP-ответ при этом остаётся 200 (событие уже удалено из JSON).
- **Embedding failure**: событие сохраняется в JSON, вектор не обновляется (warning в лог).
- На старте синхронизируются все события из `EventStore`; счётчик успешных логируется `Startup sync complete: X/Y events vectorized`.

## 7. Хранилища

### 7.1 JSON-персистентность (`shared.JsonFileStore`)

Оба доменных стора наследуют `JsonFileStore[T]`:

- `EventStore` (`model = Event`, `entity_name = "events"`) → `DATA_DIR/events_data.json`;
- `ChatStore` (`model = ChatSession`, `entity_name = "chat sessions"`) → `DATA_DIR/chats_data.json`.

Поведение базового класса:

- при инициализации `_load()` читает JSON-массив, каждый элемент → `model.from_dict(item)`, ключ — `item.id`;
  если файла нет — пустой стор; ошибка чтения/парсинга логируется, стор становится пустым;
- `_save()` записывает все элементы (`item.to_dict()`) в файл с `ensure_ascii=False`, `indent=2`;
- `get_by_id(id)`, `get_all()`, `count()` — общие методы.

`EventStore` добавляет `create`, `get`, `update`, `delete`; `update(event_id, updates)` применяет только поля из
`Event.model_fields` (кроме `id`) и сохраняет файл.

`ChatStore`:

- `create_session(title=DEFAULT_CHAT_TITLE)` — новая сессия;
- `add_message(session_id, role, content)` — добавляет `ChatMessage`, обновляет `updated_at`,
  авто-заголовок: первый `user`-месседж при заголовке `"Новый чат"` → `content[:50] + ("..." если >50)`;
- `get_session`, `delete_session`, унаследованные `get_all`, `count`.

Модели чата:

| Модель | Поля |
|---|---|
| `ChatMessage` | `role: str` (`"user"` / `"assistant"`), `content: str`, `timestamp: datetime` |
| `ChatSession` | `id: str` (UUID4), `title: str` (1..200, default «Новый чат»), `messages: List[ChatMessage]`, `created_at`, `updated_at` |

`to_dict`/`from_dict` используют `model_dump(mode="json")` / `model_validate` (даты сериализуются в ISO-строки).

### 7.2 Qdrant (`event_store/vector_store.py`)

| Параметр | Значение |
|---|---|
| Коллекция | `COLLECTION_NAME = "events"` |
| Размер вектора | `VECTOR_SIZE = 2048` (Giga-Embeddings-instruct-3B) |
| Метрика | `Distance.COSINE` |
| URL по умолчанию | `QDRANT_URL` env или `http://localhost:6333` |
| Таймаут клиента | `timeout=10` |

- `init_collection()` — идемпотентно проверяет наличие коллекции и создаёт её при отсутствии (`_initialized`).
- `upsert(doc_id, vector, metadata)` — точка с `id=doc_id`, `vector`, `payload=metadata` (формат — `Event.vector_payload()`).
- `delete(doc_id)` — `points_selector=[doc_id]`, ошибки логируются, возвращается `bool`.
- `search(query_vector, top_k=5, filters=None)` — `query_points(..., with_payload=True)`, возвращает список
  `(score, payload)`; при переданных `filters: dict` строит `Filter(must=[FieldCondition(MatchValue)])`.
- `count()` — `get_collection(...).points_count`.
- Если `qdrant-client` не установлен — `_client = None`, методы деградируют (`[]`/`0`/`False`, логирование warning).
- Qdrant-клиент создаётся один раз в `server.py` (`vector_db`) и переиспользуется через инъекцию в
  `RagPipeline(vector_store=vector_db)` → `Retriever` → `QdrantRetriever`.

## 8. Интеграция с LLM (cloud.ru)

`shared/llm_client.py` — единая точка интеграции с OpenAI-совместимым API cloud.ru:

| Константа / функция | Значение / поведение |
|---|---|
| `CLOUD_API_BASE_URL` | `https://foundation-models.api.cloud.ru/v1` |
| `DEFAULT_CHAT_MODEL` | `GigaChat/GigaChat-4-708B-A41` |
| `DEFAULT_EMBEDDING_MODEL` | `ai-sage/Giga-Embeddings-instruct-3B` |
| `build_cloud_client(api_key=None, component="LLM")` | Возвращает `openai.OpenAI(api_key, base_url)` или `None`, если SDK не установлен / ключа нет (источник ключа: аргумент или env `CLOUD_API_KEY`); пишет warning с именем компонента |
| `chat_completion(client, *, system_prompt, user_prompt, model, temperature, max_tokens)` | Один вызов `chat.completions.create` с `[system, user]`; возвращает `content` или `""` при отсутствии `choices` |

Потребители:

| Компонент | Модель | Параметры | Поведение без клиента |
|---|---|---|---|
| `GigaChatIntentClassifier` | `model_name` (default `DEFAULT_CHAT_MODEL`) | `temperature` (default `0.0`), `max_tokens=2500` | mock-ответ OOS |
| `QueryRewriter` | `DEFAULT_CHAT_MODEL` | `temperature=0.0`, `max_tokens=500` | исходный запрос |
| `ResponseGenerator` | `DEFAULT_CHAT_MODEL` | `temperature=0.0`, `max_tokens=2500` | `_fallback_response` |
| `EmbeddingClient` | `model` (default `DEFAULT_EMBEDDING_MODEL`) | `embeddings.create(model, input=text)` | `embed()` возвращает `None`, `is_available == False` |

`EmbeddingClient` также предоставляет `embed_batch(texts)` — последовательный вызов `embed` для каждого текста.

## 9. HTTP API (`server.py`)

Все ошибки FastAPI имеют формат `{"detail": "..."}`. Валидационные ошибки Pydantic — `422`.

### 9.1 Сводная таблица эндпоинтов

| Метод | Путь | Назначение | Успех | Ошибки |
|---|---|---|---|---|
| `GET` | `/` | Отдать `static/index.html` (веб-интерфейс) | `200` HTML | — |
| `GET` | `/static/*` | Статика (монтируется, если `static/` существует) | `200` | `404` |
| `POST` | `/api/events` | Создать событие + векторизовать | `201` `{"id", "message"}` | `422` |
| `GET` | `/api/events?page=&page_size=` | Список событий с пагинацией (`page>=1`, `1<=page_size<=100`, default 1/10) | `200` `{"items", "total", "page", "page_size", "total_pages"}` | `422` |
| `GET` | `/api/events/{event_id}` | Получить событие | `200` событие | `404` "Event not found" |
| `PUT` | `/api/events/{event_id}` | Частичное обновление + переиндексация при необходимости | `200` `{"id", "message"}` (или `"No changes"`) | `404`, `422` |
| `DELETE` | `/api/events/{event_id}` | Удалить событие и точку в Qdrant | `200` `{"id", "message"}` | `404` |
| `POST` | `/api/search` | Семантический поиск событий | `200` `VectorSearchResult[]` | `503` "Embedding service unavailable", `422` |
| `GET` | `/api/health` | Статус и счётчики | `200` `{"status": "ok", "events_count", "qdrant_points", "embedding": "enabled"/"disabled"}` | — |
| `POST` | `/api/seed` | Заполнить демо-событиями, если стор пуст | `201` `{"message", "count"}` или `{"message": "...skipping seed."}` | — |
| `GET` | `/api/template` | Скачать JSON-шаблон импорта | `200` JSON-массив (3 примера, `participation_count: 0`) | — |
| `POST` | `/api/import` | Пакетный импорт событий из JSON-файла (multipart `file`) | `200` `{"created", "skipped", "errors", "error_details"}` | `422` невалидный JSON / не массив / ошибка чтения |
| `POST` | `/api/chats` | Создать чат-сессию | `201` `{"id", "title"}` | — |
| `GET` | `/api/chats` | Список чатов | `200` `[{"id", "title", "message_count", "updated_at"}]` | — |
| `GET` | `/api/chats/{session_id}` | Чат со всеми сообщениями | `200` `ChatMessageResponse` | `404` "Chat session not found" |
| `POST` | `/api/chats/{session_id}/message` | Отправить сообщение → RAG-ответ | `200` `ChatMessageResponse` | `404`, ошибки пайплайна → fallback-ответ в 200 |
| `DELETE` | `/api/chats/{session_id}` | Удалить чат | `200` `{"message": "Chat deleted"}` | `404` |

`ChatMessageResponse`: `{"session_id": str, "title": str, "messages": [{"role", "content", "timestamp"}]}`.
`ChatMessageRequest`: `{"session_id": Optional[str], "content": str}` (`session_id` из body не используется,
идентификатор берётся из path).

### 9.2 Детали ключевых эндпоинтов

**Создание события (`POST /api/events`)**

1. Тело валидируется схемой `EventCreate(EventBase)` (включая теги).
2. `event = Event(**body.model_dump())`, `store.create(event)`.
3. `_vectorize_event(event)`: `embedding_client.embed(event.text_for_embedding())` →
   `vector_db.upsert(doc_id=event.id, vector, metadata=event.vector_payload())`.
4. Ответ `201`: `{"id": event.id, "message": "Event created and vectorized"}`.

**Обновление события (`PUT /api/events/{event_id}`)**

1. `event = store.get(id)`; нет → `404`.
2. `updates = body.model_dump(exclude_unset=True)`; пусто → `200 {"message": "No changes"}`.
3. `validated = Event.model_validate({**event.to_dict(), **updates})` — ошибки → `422`.
4. `updated = store.update(id, validated.model_dump(exclude={"id"}))`.
5. Если `updates` содержит любое из `VECTOR_FIELDS` (`title`, `description`, `location`, `tags`) → `_vectorize_event(updated)`.
6. Ответ `200`: `{"id", "message": "Event updated"}`.

**Поиск (`POST /api/search`)**

Тело: `{"query": str, "top_k": int (1..50, default 5)}`.

1. `vector = embedding_client.embed(body.query)`; `None` → `503`.
2. `results = vector_db.search(vector, top_k=body.top_k)` — список `(score, payload)`.
3. Для каждого результата событие ищется в `EventStore` по `payload["event_id"]`; «висячие» точки,
   которых уже нет в сторе, пропускаются.
4. Ответ — массив `VectorSearchResult`: `event_id`, `title` (из payload или события), `location` (из события),
   `score` (округлён до 4 знаков), `tags` (из payload или события).

**Пакетный импорт (`POST /api/import`)**

- `file: UploadFile` (multipart); содержимое декодируется UTF-8 и парсится `json.loads`.
- Ожидается JSON-массив объектов события.
- Для каждой строки: `Event.from_dict(item)`; ошибка → запись в `errors` (`{"row": i+1, "error": str}`).
- Дедупликация по `title` через множество `existing_titles` (из стора + добавленные в этом импорте);
  дубликат → `skipped += 1`.
- Успешные сохраняются и векторизуются.
- Ответ: `{"created": int, "skipped": int, "errors": int, "error_details": errors[:10]}`.

**Seed и шаблон**

- `SAMPLE_EVENTS` — 4 демо-события (эко, событийное, интеллектуальное, социальное).
- `TEMPLATE_DATA` — первые 3 события из `SAMPLE_EVENTS` с добавленным `participation_count: 0`.
- `POST /api/seed`: если стор не пуст, возвращает сообщение о пропуске; иначе создаёт все `SAMPLE_EVENTS`
  и векторизует их.

**Чат (`POST /api/chats/{session_id}/message`)**

1. Проверка сессии → `404`, если нет.
2. `history = [(m.role, m.content) for m in session.messages]` (история **до** нового сообщения).
3. `chat_store.add_message(session_id, "user", content)` (авто-заголовок при первом сообщении).
4. `rag_pipeline.run(query=content, history=history, top_k=5)`.
5. `ai_text = result["response"]["text"]`; любое исключение → лог + текст
   `«Получил ваш вопрос: «{content[:100]}»\n\n(Ошибка при обработке — проверьте логи)»`.
6. `chat_store.add_message(session_id, "assistant", ai_text)` и ответ `ChatMessageResponse`.

### 9.3 Жизненный цикл приложения (`lifespan`)

```mermaid
flowchart LR
    Import["Импорт server.py<br/>mkdir DATA_DIR, синглтоны,<br/>RagPipeline, статика"] --> Startup["lifespan startup"]
    Startup --> InitQ["vector_db.init_collection()"]
    InitQ --> Sync["Для каждого события<br/>_vectorize_event(event)"]
    Sync --> Serve["Обработка HTTP-запросов"]
    Serve --> Shutdown["lifespan shutdown:<br/>yield завершён"]
```

Синглтоны модуля: `data_dir`, `store` (EventStore), `vector_db` (QdrantVectorStore), `embedding_client`,
`chat_store`, `rag_pipeline`. Все запросы разделяют эти экземпляры.

## 10. Веб-интерфейс (`static/index.html`)

Один HTML-файл без сборки: CSS и JS инлайн, раздаётся через `GET /`.

- **Вкладки**: «Мероприятия» и «ИИ-чат» (`data-tab` на кнопках, `switchTab()` переключает `.tab-btn`/`.tab-content`;
  при открытии чата вызывает `loadChatSessions()`).
- **Теги**: единый массив `TAGS` (`value`, `label`, `short`) → `renderTagInputs()` заполняет `<select id="c_tag">`
  и чекбоксы `#m_tags`; `TAG_LABELS` строится из `TAGS` для бейджей в таблице/поиске.
- **HTTP-хелпер**: `api(method, path, body)` → `fetch(API + path)` (JSON-тело только если `body !== undefined`),
  ошибки `new Error(data?.detail || r.statusText)`. Для multipart-импорта используется отдельный `fetch`.
- **Мероприятия**:
  - `loadEvents(page)` — `GET /api/events?page&page_size=10`, сохраняет `window._events`, рендерит таблицу
    (ID, название/описание, дата, место, часы, теги, действия), пагинацию `renderPagination`, статистику `updateStats`;
  - форма создания → `POST /api/events` с `tags: [значение select]`;
  - модалка редактирования (`openModal`/`saveEvent`) → `PUT /api/events/{id}`, требует минимум один тег;
    `date_time` берётся из `datetime-local` (`slice(0,16)`) или `null`;
  - `deleteEvent` → `DELETE /api/events/{id}` с подтверждением;
  - `doSearch` → `POST /api/search` (`top_k: 5`), вывод score и тегов;
  - `downloadTemplate` — ссылка на `/api/template`; `doImport` — `FormData` → `POST /api/import`,
    вывод `created/skipped/errors` и первых ошибок.
- **Чат**: список сессий, создание, открытие (`openChat`), отправка с оптимистичным добавлением сообщения
  пользователя и откатом при ошибке (`sendMessage`), удаление (`deleteChat`). Рендер сообщений —
  `chatMessageInner`/`createChatMessageEl` (контент экранируется `esc()`).
- **Уведомления**: `toast(msg, ok)` — плашка `#status` на 3 секунды.

## 11. Конфигурация и развёртывание

### 11.1 Переменные окружения

| Переменная | Где читается | Назначение | Default |
|---|---|---|---|
| `CLOUD_API_KEY` | `shared/llm_client.build_cloud_client` | Ключ cloud.ru для LLM и embeddings | — (без ключа LLM/embeddings в деградированном режиме) |
| `QDRANT_URL` | `server.py`, `QdrantVectorStore` | URL Qdrant | `http://localhost:6333` |
| `DATA_DIR` | `server.py` | Каталог JSON-файлов (`events_data.json`, `chats_data.json`) | `/app/data` |

`server.py` создаёт `DATA_DIR` при импорте (`Path(...).mkdir(parents=True, exist_ok=True)`).

### 11.2 Docker Compose

```mermaid
flowchart LR
    subgraph Compose["docker compose"]
        subgraph App["volunteer-rag (build: .)"]
            Uvicorn["uvicorn server:app<br/>:8000"]
        end
        subgraph QD["qdrant (qdrant/qdrant:latest)"]
            QdrantSvc["Qdrant :6333"]
        end
        VolData[("volume events_data<br/>/app/data")]
        VolQ[("volume qdrant_data<br/>/qdrant/storage")]
        Uvicorn -->|"QDRANT_URL=http://qdrant:6333"| QdrantSvc
        Uvicorn --- VolData
        QdrantSvc --- VolQ
    end
    User[("Клиент / браузер")] -->|":8000"| Uvicorn
```

- `Dockerfile`: `python:3.12-slim`, `WORKDIR /app`, установка `requirements.txt`, копирование
  `intent_classifier/`, `event_store/`, `chat_store/`, `rag_system/`, `shared/`, `static/`, `server.py`,
  создание `/app/data`, `CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]`.
- `docker-compose.yml`:
  - `qdrant`: `qdrant/qdrant:latest`, порт `6333:6333`, volume `qdrant_data:/qdrant/storage`, `restart: unless-stopped`;
  - `volunteer-rag`: `build: .`, порт `8000:8000`, env `CLOUD_API_KEY=${CLOUD_API_KEY}`,
    `DATA_DIR=/app/data`, `QDRANT_URL=http://qdrant:6333`, volume `events_data:/app/data`,
    `depends_on: [qdrant]`, `restart: unless-stopped`.
- Без `CLOUD_API_KEY` контейнер поднимается, но LLM/embeddings работают в деградированном режиме
  (см. раздел 5.4).

### 11.3 Локальный запуск

```powershell
python -m pip install -r requirements.txt
$env:CLOUD_API_KEY = "..."
$env:DATA_DIR = "./data"
uvicorn server:app --reload --port 8000
```

Тесты: `python -m pytest -q`.

## 12. Надёжность, ограничения и компромиссы

Что уже есть:

- graceful-деградация LLM-компонентов при отсутствии `CLOUD_API_KEY` / `openai`;
- graceful-деградация embeddings и Qdrant при отсутствии ключа/пакета;
- валидация входных данных Pydantic (включая частичные обновления);
- перехват исключений LLM в rewrite/generator и исключений RAG-пайплайна в чате;
- best-effort удаление точки в Qdrant (ошибка логируется, не ломает HTTP-ответ);
- ошибки загрузки JSON-файлов не роняют приложение (стор стартует пустым);
- per-row ошибки и дедупликация в пакетном импорте.

Известные ограничения (текущее состояние):

- нет аутентификации/авторизации и rate limiting — API открыт;
- JSON-сторы: запись неатомарна (нет temp-file + rename), нет блокировок; состояние в памяти процесса,
  поэтому несколько воркеров/инстансов будут рассинхронизированы;
- `QdrantVectorStore.init_collection/upsert/search` не перехватывают ошибки соединения: при недоступном Qdrant
  возможны падение старта приложения (`lifespan`) и `500` на `/api/search` / создании события;
  `/api/search` также не обёрнут в try/except;
- при ошибке Qdrant после записи в JSON (create/update) возможна рассинхронизация стора и индекса;
- размерность вектора `VECTOR_SIZE = 2048` захардкожена: смена embedding-модели требует пересоздания коллекции;
- `articles`/`projects` — заглушки `MockStore`, всегда возвращают пустой список;
- `ResponseGenerator` возвращает plain-dict; схема `RagResponse` не валидирует ответ жестко;
- история чата передаётся в LLM целиком без ограничения длины/окна;
- `participant_count` не изменяется через API (только поле события/импорта);
- промпты и названия моделей заданы константами в коде, не вынесены в конфиг.

## 13. Тесты

| Файл | Что покрывает |
|---|---|
| `tests/test_intent.py` | Модель `CompositeUserIntent`: defaults, сериализация, валидация enum |
| `tests/test_classifier.py` | `GigaChatIntentClassifier`: init/mock mode, batch, парсинг markdown-ответов |
| `tests/test_shared.py` | `strip_code_fences`, `format_dialogue_history`, `build_cloud_client`, `chat_completion` |
| `tests/test_event_store.py` | `Event` round-trip без мутации, валидация тегов, `vector_payload`, `EventStore` и `ChatStore` с персистентностью |
| `tests/test_rag_pipeline.py` | `analyze_intent` (OOS, targets, rewrite), `Retriever`/`QdrantRetriever`, `ResponseGenerator` (парсинг, fallback) |
| `tests/test_server_api.py` | Смоук FastAPI с фейковым Qdrant и без ключа: CRUD, поиск, 422, шаблон/импорт/seed, чат |

Запуск: `python -m pytest -q` (тесты не требуют сети, Qdrant и API-ключа).

## 14. Точки расширения

- **Новый стор** (например, реальные статьи/проекты): реализовать `search(query_vector, query_text, top_k)`
  (как у `MockStore`/`QdrantRetriever`), зарегистрировать в `Retriever._stores` и добавить маппинг
  в `rag_system/intent_analyzer.py::ENTITY_TO_STORE`.
- **Новое поле события**: добавить в `EventBase`; при необходимости участвовать в эмбеддинге —
  в `text_for_embedding()`/`vector_payload()`; если поле searchable — добавить в `VECTOR_FIELDS` в `server.py`.
- **Новый эндпоинт**: добавить в `server.py`; для валидации переиспользовать `EventBase`/`EventUpdate`.
- **Другая LLM/embedding-модель**: изменить константы в `shared/llm_client.py` или передать параметры
  в конструкторы компонентов; для embeddings — согласовать `VECTOR_SIZE`.
- **Новый промпт**: `CLASSIFICATION_SYSTEM_PROMPT` (`intent_classifier/classifier.py`),
  `SYSTEM_PROMPT` (`rag_system/query_rewriter.py`, `rag_system/response_generator.py`).
- **Новый формат хранения**: заменить `JsonFileStore` на реализацию с тем же контрактом
  (`get_by_id`, `get_all`, `count`, `_load`, `_save`) или адаптировать `EventStore`/`ChatStore`.





