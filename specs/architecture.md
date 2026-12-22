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
│   └── index.html                 # SPA: события + чат + лаборатория бенчмарков (HTML/CSS/JS в одном файле)
├── shared/                        # Общая инфраструктура
│   ├── llm_client.py              # Фабрика OpenAI-клиента, chat_completion, TokenUsage, модели
│   ├── text_utils.py              # strip_code_fences, format_dialogue_history
│   └── json_store.py              # JsonFileStore[T] — JSON-персистентность для pydantic-моделей
├── event_store/                   # Домен мероприятий
│   ├── models.py                  # EventBase, Event, VALID_TAGS, TAG_LABELS
│   ├── storage.py                 # EventStore(JsonFileStore[Event])
│   ├── embedding_client.py        # EmbeddingClient (cloud.ru embeddings)
│   └── vector_store.py            # QdrantVectorStore (collection "events")
├── chat_store/                    # Домен чатов
│   ├── models.py                  # ChatMessage (+ usage, event_ids), ChatSession, DEFAULT_CHAT_TITLE
│   └── store.py                   # ChatStore(JsonFileStore[ChatSession])
├── profile_store/                 # Профиль пользователя (интересы + «о себе»)
│   ├── models.py                  # UserProfile, to_prompt_dict
│   └── storage.py                 # ProfileStore — один JSON-объект profile_data.json
├── intent_classifier/             # Классификатор намерения
│   ├── intent.py                  # CompositeUserIntent и вложенные модели
│   ├── features.py                # intent_features: правила/леммы (теги, исключения, анафора, OOS)
│   ├── resolver.py                # IntentResolver: выводы из признаков в CompositeUserIntent
│   ├── classifier.py              # GigaChatIntentClassifier: rules-first + LLM fallback
│   ├── cli.py                     # CLI: single / batch
│   └── __main__.py                # python -m intent_classifier
├── rag_system/                    # RAG-конвейер
│   ├── base.py                    # BaseRagPipeline — общий интерфейс механизмов RAG
│   ├── registry.py                # RAG_TYPE_INFO / RAG_TYPE_IDS — метаданные выбора RAG
│   ├── pipeline_v2.py             # RagPipelineV2 — модульный v2: naive / HyDE / rewrite
│   ├── hyde.py                    # HyDEGenerator — гипотетический документ для поиска
│   ├── intent_analyzer.py         # IntentAnalysis, analyze_intent
│   ├── query_rewriter.py          # QueryRewriter
│   ├── retriever.py               # Retriever, QdrantRetriever, MockStore, EventStoreRetriever
│   ├── response_generator.py      # ResponseGenerator + промпты + fallback
│   └── schemas.py                 # RagResponse (text, events, intent_detected)
├── benchmark/                     # Лаборатория бенчмарков
│   ├── models.py                  # BenchmarkCase (expected+excluded), Benchmark, template
│   ├── store.py                   # BenchmarkStore — персистентные бенчмарки + активный id
│   ├── metrics.py                 # extract_event_ids, build_row, relabel_row, compute_metrics
│   └── runner.py                  # BenchmarkRunner — фоновый прогон, прогресс, состояние, CSV
├── tests/                         # pytest: intent, classifier, shared, stores, RAG, benchmark, API-смоук
├── specs/                         # Спецификации (этот файл + intent-classifier.md)
├── benchmark_example.json         # Пример: 25 запросов с expected/excluded id
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## 4. Модули и ответственность

| Модуль / класс | Ответственность | Ключевые методы |
|---|---|---|
| `shared/llm_client.py` | Единая точка создания OpenAI-совместимого клиента cloud.ru, вызова chat completion и учёта токенов | `TokenUsage`, `build_cloud_client`, `chat_completion(..., usage=TokenUsage)`, `extract_chat_usage`, `extract_embedding_usage` |
| `shared/text_utils.py` | Текстовые утилиты для LLM-компонентов | `strip_code_fences(raw)`, `format_dialogue_history(history)` |
| `shared/json_store.py` | Базовый in-memory стор pydantic-моделей с сохранением в JSON-файл | `_load`, `_save`, `get_by_id`, `get_all`, `count` |
| `event_store/models.py` | Модель мероприятия, валидация тегов, текст для эмбеддинга, payload для Qdrant | `EventBase`, `Event.to_dict/from_dict`, `text_for_embedding`, `vector_payload` |
| `event_store/storage.py` | CRUD мероприятий поверх `JsonFileStore[Event]` | `create`, `get`, `update`, `delete` (+ унаследованные `get_all`, `count`) |
| `event_store/embedding_client.py` | Получение embedding-вектора через cloud.ru | `embed`, `embed_batch`, `is_available` |
| `event_store/vector_store.py` | Работа с Qdrant: коллекция, upsert, delete, поиск, count, проверка существующих точек | `init_collection`, `upsert`, `delete`, `existing_ids`, `search`, `count` |
| `chat_store/models.py` | Модели чата | `ChatMessage` (`role`, `content`, `timestamp`, `usage`, `event_ids`), `ChatSession`, `DEFAULT_CHAT_TITLE` |
| `chat_store/store.py` | Сессии и сообщения чата, авто-заголовок, token usage и рекомендованные event_id | `create_session`, `get_session`, `add_message`, `delete_session` |
| `profile_store/models.py` | Профиль пользователя: интересы (коды тегов) и «о себе» | `UserProfile`, `to_dict/from_dict`, `to_prompt_dict` (интересы → русские метки) |
| `profile_store/storage.py` | JSON-персистентность профиля (`DATA_DIR/profile_data.json`) | `ProfileStore.get/update/prompt_profile` |
| `intent_classifier/intent.py` | Контракт результата классификации | `CompositeUserIntent`, `IntentConstraints`, `ContextDependencies`, `IntentClassificationResult` |
| `intent_classifier/classifier.py` | Классификация намерения через LLM; mock-режим | `classify(query, history)`, `classify_batch(queries, histories)` |
| `intent_classifier/cli.py` | CLI для одиночной/пакетной классификации | `single`, `batch` |
| `rag_system/intent_analyzer.py` | Преобразование `CompositeUserIntent` → действия пайплайна | `analyze_intent(intent) -> IntentAnalysis` |
| `rag_system/query_rewriter.py` | Переписывание запроса по причине из анализа | `rewrite(query, reason, context)` |
| `rag_system/retriever.py` | Поиск по сторам и нормализация документов | `Retriever.search(...)`, `QdrantRetriever.search(...)`, `MockStore.search(...)`, `EventStoreRetriever.search_by_id(...)` |
| `rag_system/response_generator.py` | Генерация JSON-ответа LLM + fallback | `generate(query, retrieved_docs, target_entities, action_types)`, `_parse_response`, `_fallback_response` |
| `rag_system/base.py` | Общий контракт механизмов RAG | `BaseRagPipeline.run(query, history, top_k, usage)` |
| `rag_system/registry.py` | Список и описания доступных RAG-механизмов | `RAG_TYPE_INFO`, `RAG_TYPE_IDS` |
| `rag_system/pipeline.py` | Оркестрация модульного RAG-конвейера | `RagPipeline.run(query, history, top_k, usage)` |
| `rag_system/naive_pipeline.py` | Наивный RAG: эмбеддинг запроса → поиск → LLM | `NaiveRagPipeline.run(query, history, top_k, usage)` |
| `benchmark/models.py` | Схема кейса бенчмарка, шаблон, парсинг загрузки | `BenchmarkCase`, `BENCHMARK_TEMPLATE`, `parse_benchmark_cases` |
| `benchmark/metrics.py` | Извлечение предсказанных ID, разметка релевантности, микро-метрики | `extract_event_ids`, `build_row`, `compute_metrics` |
| `benchmark/runner.py` | Загрузка датасета, фоновый прогон, прогресс, результаты | `BenchmarkRunner.load/start/run_sync/run_snapshot` |
| `server.py` | HTTP API, синглтоны, lifespan, статика, seed/import, выбор RAG, лаборатория | эндпоинты `/api/*`, `rag_pipelines`, `benchmark_runner`, `_vectorize_event`, `lifespan` |
| `static/index.html` | Веб-интерфейс: события, поиск, импорт, чат, лаборатория | `api()`, `loadEvents()`, `switchTab()`, `sendMessage()`, `renderTagInputs()`, `renderBenchmarkRun()` |

### Граф зависимостей модулей

```mermaid
flowchart BT
    shared["shared"]
    event_store["event_store"]
    chat_store["chat_store"]
    intent_classifier["intent_classifier"]
    rag_system["rag_system"]
    benchmark["benchmark"]
    server["server.py"]
    static["static/index.html"]

    event_store --> shared
    chat_store --> shared
    intent_classifier --> shared
    rag_system --> shared
    benchmark --> shared
    rag_system --> intent_classifier
    rag_system --> event_store
    benchmark --> rag_system
    server --> event_store
    server --> chat_store
    server --> rag_system
    server --> benchmark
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

Классификатор — **rules-first**:

1. `extract_intent_features(query, history)` (`intent_classifier/features.py`) извлекает элементарные
   детерминированные признаки: `tags` (5 направлений по словарю стемов), `has_exclusions` («кроме/без/не хочу/не подходит»),
   `has_anaphora` + `has_history`, `has_first_person_interest`, `explicit_topic`, `oos_signal` (стих/код/перевод…),
   `article_signal` (как оформить/правила), `recommendation_signal`, `implicit_preferences_signal`.
2. `resolve_intent(features)` (`intent_classifier/resolver.py`) детерминированно собирает `CompositeUserIntent`:
   `target_entities=["event"]` (или `["article"]` для явных инструкций), `filters.tags`, `needs_query_rewrite`/`rewrite_reason`
   по правилам: exclusions → `recommend_with_exclusions`; анафора + история → `dialogue_history_required`;
   неявные предпочтения без явной темы → `implicit_preferences`; явная тема без исключений/анафоры → rewrite **не нужен**
   (профиль не подменяет тему); OOS-сигнал → `is_in_scope=False`.
3. LLM вызывается **только** если `features.needs_llm_fallback` (нет ни тегов, ни исключений, ни анафоры, ни явной темы)
   и клиент доступен: короткий плоский JSON-контракт (`is_in_scope`, `target_entities`, `action_types`,
   `needs_query_rewrite`, `rewrite_reason`, `filters`), `max_tokens=800`. При ошибке API (в т.ч. 429) или невалидном JSON
   логируется ошибка и возвращается rule-based intent (запрос не падает).
   Без `CLOUD_API_KEY` классификатор тоже работает на правилах.
4. Ответ LLM (fallback) очищается от markdown-обёрток (`strip_code_fences`) и валидируется в `CompositeUserIntent`.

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
| `needs_query_rewrite` | `Optional[bool]` | Решение классификатора: нужно ли переписывать запрос перед поиском; `None` — не передано (legacy fallback) |
| `rewrite_reason` | `str` | `""`, `implicit_preferences`, `recommend_with_exclusions`, `dialogue_history_required`; нормализуется валидатором |
| `filters.tags` | `list[str]` | Направления волонтёрства из запроса: `tag_eco_1`, `tag_soc_1`, `tag_evn_1`, `tag_int_1`, `tag_don_1` (валидатор отбрасывает неизвестные/дубли) |

Вложенные модели используют `ConfigDict(extra="ignore")`; доступны `to_dict`, `to_json`, `from_json`, `from_dict`.
Классификатор теперь явно заполняет `needs_query_rewrite`/`rewrite_reason` (например, «что-нибудь кроме
юридической темы» → `true` + `recommend_with_exclusions`) и `filters.tags` по явным направлениям запроса;
в промпте зафиксировано, что сейчас база знаний — мероприятия (события).

**Шаг 2. Анализ намерения — `analyze_intent`**

`IntentAnalysis` (dataclass): `intent`, `needs_query_rewrite`, `rewrite_reason`, `search_targets`,
`filters: IntentFilters`; свойство `is_oos = intent is not None and not intent.is_in_scope`.

Правила:

1. `is_in_scope == False` → ранний выход: `search_targets=[]`, `filters=[]`, rewrite не нужен, `is_oos=True`.
2. Маппинг `target_entities` → хранилища (`ENTITY_TO_STORE`) с дедупликацией:
   `event → events`, `article → articles`, `project → projects`; для `user_profile` стора нет.
   Если `search_targets` пуст (а запрос in-scope), по умолчанию подставляется `events`.
3. `filters = intent.filters` (теги направлений прокидываются в Qdrant как метаданные-фильтр).
4. Rewrite-решение:
   - если классификатор вернул `needs_query_rewrite is True` — rewrite включается, `rewrite_reason` берётся из
     `intent.rewrite_reason` (fallback: legacy-эвристика / `implicit_preferences`);
   - если `needs_query_rewrite is False` — rewrite выключен (решение классификатора приоритетно);
   - если `None` (legacy/старые ответы) — fallback по приоритету:
     `constraints.has_implicit_preferences` → `implicit_preferences`;
     `constraints.has_exclusions` → `recommend_with_exclusions`;
     `context_dependencies.requires_dialogue_history` → `dialogue_history_required`.

**Шаг 3. Переписывание запроса — `QueryRewriter.rewrite`**

- Вызывается только при `analysis.needs_query_rewrite`.
- `context` — отформатированная история диалога (или `None`); `profile` — профиль пользователя
  (`{"interests": ["Экологическое", "Социальное"], "about": "…"}`, метки интересов формирует `UserProfile.to_prompt_dict`).
- Промпт: system `SYSTEM_PROMPT` + user `reason / original_query / context / user_profile`
  (`_format_profile` добавляет строки `- интересы: …` и `- о себе: …`); `temperature=0.0`, `max_tokens=500`.
- System-промпт для `recommend_with_exclusions` требует: явно добавить исключения, использовать интересы и «о себе»
  для формулировки запроса, а если исключаемая тема упоминается в профиле/«о себе» — удалить её оттуда и не учитывать.
- Клиент недоступен → возвращается исходный `query`; ошибка LLM → логируется и возвращается исходный `query`.
- Пустой ответ LLM → `rewritten.strip() or query`.

**Шаг 4. Поиск — `Retriever`**

- Поиск выполняется, только если `analysis.search_targets` не пуст и передан `embedding_client`.
- Запрос эмбеддится: `EmbeddingClient.embed(rewritten_query)`; при `None` — warning и пустые результаты.
- `filters = {"tags": analysis.filters.tags}` (если теги есть) передаётся `Retriever.search` →
  `QdrantRetriever.search` → `QdrantVectorStore.search`; Qdrant строит `Filter(must=[FieldCondition(key="tags",
  match=MatchAny(any=[...]))])` (OR по направлениям, см. раздел 7.2).
- Fallback-логика: если поиск с фильтром вернул пусто — повтор без фильтра; если целевые сторы (например,
  `articles`) пусты, а `events` в targets нет — повтор по `events` (с фильтром, затем без него).
  Это гарантирует, что модульный RAG не теряет мероприятия из-за пустого `MockStore` или слишком строгого фильтра.
- `Retriever.search(query_vector, query_text, targets, top_k, filters)` идёт по `self._stores`:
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
  "rag_type": "modular",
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
  "response": { "text": "…", "events": ["event_id"], "intent_detected": true },
  "token_usage": {
    "prompt_tokens": 1200,
    "completion_tokens": 150,
    "embedding_tokens": 42,
    "total_tokens": 1392,
    "llm_calls": 2,
    "embedding_calls": 1
  }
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
    HasEvents -- "да" --> Existing["vector_db.existing_ids(ids)<br/>проверка точек в Qdrant"]
    Existing --> Loop["Для событий без точки: _vectorize_event"]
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
- На старте `_sync_events_to_vector_db()` запрашивает `vector_db.existing_ids(ids)` (Qdrant `retrieve` по id)
  и векторизует только события, для которых точки ещё нет; уже проиндексированные пропускаются.
  Счётчики логируются: `Startup sync complete: X/Y events vectorized (Z already indexed)`,
  при отсутствии недостающих — `Startup sync: all N events already indexed, nothing to do.`

## 7. Хранилища

### 7.1 JSON-персистентность (`shared.JsonFileStore`)

Доменные сторы:

- `EventStore` (`model = Event`, `entity_name = "events"`) → `DATA_DIR/events_data.json` (`JsonFileStore[Event]`);
- `ChatStore` (`model = ChatSession`, `entity_name = "chat sessions"`) → `DATA_DIR/chats_data.json` (`JsonFileStore[ChatSession]`);
- `ProfileStore` (единичный объект, не список) → `DATA_DIR/profile_data.json`:
  `get() -> UserProfile`, `update(profile) -> UserProfile`, `prompt_profile() -> {"interests": [метки], "about": str}`.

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
| `ChatMessage` | `role: str` (`"user"` / `"assistant"`), `content: str`, `timestamp: datetime`, `usage: Optional[dict]`, `event_ids: List[str]` (id мероприятий из `response.events`) |
| `ChatSession` | `id: str` (UUID4), `title: str` (1..200, default «Новый чат»), `messages: List[ChatMessage]`, `created_at`, `updated_at` |
| `UserProfile` | `interests: List[str]` (коды из `VALID_TAGS`, без дублей), `about: str` (0..4000, trim) |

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
  `(score, payload)`; при переданных `filters: dict` строит `Filter(must=[...])`: для списковых значений
  (например `{"tags": ["tag_eco_1", "tag_soc_1"]}`) — `FieldCondition(key, MatchAny(any=[...]))` (OR),
  для скалярных — `MatchValue`; пустые списки/None игнорируются.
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
| `GET` | `/api/profile` | Текущий профиль пользователя | `200` `{"interests": [...], "about": str}` | — |
| `PUT` | `/api/profile` | Обновить профиль (интересы + «о себе») | `200` профиль | `422` невалидные интересы/длина |
| `GET` | `/api/rag-types` | Список доступных RAG-механизмов | `200` `[{"id", "title", "description"}]` | — |
| `GET` | `/api/benchmark/template` | Скачать JSON-шаблон бенчмарка | `200` массив `{"query", "expected_event_ids"}` | — |
| `POST` | `/api/benchmark` | Загрузить бенчмарк (multipart `file`) | `200` `{"loaded", "name", "total", "cases"}` | `422` невалидный JSON / строки |
| `GET` | `/api/benchmark` | Текущий загруженный бенчмарк | `200` `{"loaded", "name", "total", "cases"}` | — |
| `GET` | `/api/benchmark/run` | Статус, прогресс, метрики и результаты прогона | `200` snapshot прогона | — |
| `POST` | `/api/benchmark/run` | Запустить фоновый прогон (`{"rag_type": "naive"|"modular"}`) | `200` snapshot (status `running`) | `422` нет бенчмарка / неизвестный `rag_type`, `409` прогон уже идёт |
| `POST` | `/api/chats` | Создать чат-сессию | `201` `{"id", "title"}` | — |
| `GET` | `/api/chats` | Список чатов | `200` `[{"id", "title", "message_count", "updated_at"}]` | — |
| `GET` | `/api/chats/{session_id}` | Чат со всеми сообщениями | `200` `ChatMessageResponse` | `404` "Chat session not found" |
| `POST` | `/api/chats/{session_id}/message` | Отправить сообщение → RAG-ответ выбранного механизма | `200` `ChatMessageResponse` | `404`, `422` неизвестный `rag_type`; ошибки пайплайна → fallback-ответ в 200 |
| `DELETE` | `/api/chats/{session_id}` | Удалить чат | `200` `{"message": "Chat deleted"}` | `404` |

`ChatMessageResponse`: `{"session_id": str, "title": str, "messages": [{"role", "content", "timestamp", "usage", "event_ids", "events"}]}`;
`usage` заполняется для assistant-сообщений (токены запроса), у user-сообщений — `null`.
`event_ids` — id, которые финальная генерация оставила как релевантные (`response.events`);
`events` — мини-карточки мероприятий (`id, title, description, date_time, location, hours, participation_limit,
participation_count, tags, deleted`), собираются из `EventStore` при сериализации (если событие удалено —
карточка-заглушка с `deleted: true`).
`ChatMessageRequest`: `{"session_id": Optional[str], "content": str, "rag_type": "modular"}` (`session_id` из body
не используется, идентификатор берётся из path; `rag_type` по умолчанию `"modular"`).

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

1. Проверка сессии → `404`, если нет; выбор пайплайна `pipeline = rag_pipelines[body.rag_type]`,
   неизвестный `rag_type` → `422`.
2. `history = [(m.role, m.content) for m in session.messages]` (история **до** нового сообщения).
3. `chat_store.add_message(session_id, "user", content)` (авто-заголовок при первом сообщении).
4. `tracker = TokenUsage()`; `profile = profile_store.prompt_profile()`;
   `result = pipeline.run(query=content, history=history, top_k=5, usage=tracker, profile=profile)`.
5. `ai_text = response["text"]`; `event_ids` — список строк из `response["events"]` (релевантные id финальной генерации);
   любое исключение → лог + текст `«Получил ваш вопрос: «{content[:100]}»\n\n(Ошибка при обработке — проверьте логи)»`.
6. `usage_payload = result.get("token_usage") or tracker.to_dict()` (при ошибке — `tracker.to_dict()`).
7. `chat_store.add_message(session_id, "assistant", ai_text, usage=usage_payload, event_ids=event_ids)`;
   `_chat_response` сериализует сообщения через `_chat_message_dict`, добавляя карточки `events` из `EventStore`.
   Ответ `ChatMessageResponse`.

### 9.3 Жизненный цикл приложения (`lifespan`)

```mermaid
flowchart LR
    Import["Импорт server.py<br/>mkdir DATA_DIR, синглтоны,<br/>RagPipeline, статика"] --> Startup["lifespan startup"]
    Startup --> InitQ["vector_db.init_collection()"]
    InitQ --> Sync["_sync_events_to_vector_db():<br/>векторизация только отсутствующих точек"]
    Sync --> Serve["Обработка HTTP-запросов"]
    Serve --> Shutdown["lifespan shutdown:<br/>yield завершён"]
```

Синглтоны модуля: `data_dir`, `store` (EventStore), `vector_db` (QdrantVectorStore), `embedding_client`,
`chat_store`, `profile_store` (`ProfileStore`), `rag_pipelines` (словарь
`{"modular": RagPipeline, "naive": NaiveRagPipeline}`), `rag_pipeline` (алиас на `modular`),
`benchmark_runner` (`BenchmarkRunner(rag_pipelines, profile_provider=profile_store.prompt_profile)`).
Все запросы разделяют эти экземпляры.

## 10. Веб-интерфейс (`static/index.html`)

Один HTML-файл без сборки: CSS и JS инлайн, раздаётся через `GET /`.

- **Вкладки**: «Мероприятия», «ИИ-чат», «Лаборатория» (`data-tab` на кнопках, `switchTab()` переключает
  `.tab-btn`/`.tab-content`; при открытии чата вызывает `loadChatSessions()`, лаборатории — `loadLabState()`).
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
  пользователя и откатом при ошибке (`sendMessage`), удаление (`deleteChat`). Селектор `#chatRagType`
  (заполняется из `/api/rag-types`, default `modular`) передаётся в `POST .../message` как `rag_type`.
  Рендер сообщений — `chatMessageInner`/`createChatMessageEl` (контент экранируется `esc()`, для assistant
  выводится строка токенов `fmtUsage(m.usage)` и мини-карточки мероприятий `eventCardHtml` из `m.events`).
- **Профиль**: вкладка «Профиль» (`#profileInterests` — чекбоксы из `TAGS`, `#profileAbout` — «о себе»);
  `loadProfile()` → `GET /api/profile`, `saveProfile()` → `PUT /api/profile`; профиль используется
  модульным RAG при переписывании запросов (включая исключения тем).
- **Лаборатория**: карточка «Бенчмарк» — скачивание шаблона (`/api/benchmark/template`), загрузка файла
  (`uploadBenchmark` → `POST /api/benchmark`), информация о загруженном датасете; карточка «Прогон» —
  селектор `#benchRagType`, запуск (`runBenchmark` → `POST /api/benchmark/run`), прогресс-бар и метрики
  (`renderBenchmarkRun`, polling `GET /api/benchmark/run` каждые 600 мс через `startBenchPolling`).
  Таблица результатов (`renderBenchmarkResults`) с раскрывающимися деталями по клику (`toggleBenchRow`):
  ожидаемые/предсказанные/релевантные/нерелевантные ID, токены по строке, ошибка и полный ответ RAG.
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
  `intent_classifier/`, `event_store/`, `chat_store/`, `profile_store/`, `rag_system/`, `benchmark/`, `shared/`,
  `static/`, `server.py`, создание `/app/data`, `CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]`.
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
- выбор RAG-механизма (naive/modular) в чате и лаборатории;
- сквозной учёт токенов запроса (LLM + embeddings) в чате и бенчмарке;
- фоновый прогон бенчмарка с прогрессом и per-row результатами;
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
- промпты и названия моделей заданы константами в коде, не вынесены в конфиг;
- загруженный бенчмарк и состояние/результаты прогона хранятся в памяти процесса `BenchmarkRunner`
  (не персистятся в JSON и не разделяются между воркерами; после перезапуска бенчмарк нужно загрузить снова);
- прогон бенчмарка выполняется daemon-потоком: при остановке процесса незавершённый прогон теряется;
- оценка извлекает ID из `response["events"]` и UUID-паттернов в тексте: не-UUID ожидаемые ID матчатся
  только через поле `events`; микро-точность считается по предсказанным ID (`relevant / predicted`),
  пустые предсказания дают `0.0`;
- учёт токенов опирается на `usage` из ответов OpenAI-совместимого API; если провайдер не вернул `usage`,
  токены считаются нулевыми (число вызовов LLM при этом фиксируется).

## 13. Тесты

| Файл | Что покрывает |
|---|---|
| `tests/test_intent.py` | Модель `CompositeUserIntent`: defaults, сериализация, валидация enum |
| `tests/test_classifier.py` | `GigaChatIntentClassifier`: init/mock mode, batch, парсинг markdown-ответов |
| `tests/test_shared.py` | `strip_code_fences`, `format_dialogue_history`, `build_cloud_client`, `chat_completion` |
| `tests/test_event_store.py` | `Event` round-trip без мутации, валидация тегов, `vector_payload`, `EventStore`/`ChatStore` с персистентностью, `QdrantVectorStore.existing_ids` |
| `tests/test_profile_store.py` | `UserProfile` (валидация интересов, `to_prompt_dict`), `ProfileStore` с персистентностью |
| `tests/test_rag_pipeline.py` | `analyze_intent` (OOS, targets, rewrite/exclusions), `Retriever`/`QdrantRetriever`, `ResponseGenerator`, `NaiveRagPipeline`, промпт `QueryRewriter` с профилем и исключениями |
| `tests/test_benchmark.py` | `BenchmarkCase`/парсинг, `extract_event_ids`, `build_row`, `compute_metrics` (микро-точность, токены), `BenchmarkRunner` (успех/ошибки/guard'ы, передача профиля) |
| `tests/test_server_api.py` | Смоук FastAPI с фейковым Qdrant и без ключа: CRUD, поиск, 422, шаблон/импорт/seed, чат, выбор `rag_type`, профиль, карточки мероприятий, инкрементальный startup sync, шаблон/загрузка/прогон бенчмарка |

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

## 16. Бенчмарк-лаборатория v2, фидбек и Modular RAG v2

### 16.1 Два набора id и новая метрика

`BenchmarkCase` теперь содержит `expected_event_ids` (**подходящие**) и `excluded_event_ids`
(**неподходящие**, например запрещённая тема для «кроме…»); пересечение запрещено валидатором.
Для каждого предсказанного id строка результата содержит:
`relevant_event_ids` (в `expected`), `irrelevant_event_ids` (в `excluded`), `unknown_event_ids`
(вне обоих списков — не штрафуется, но отображается и попадает в `unknown_prediction_rate`).

- `micro_precision = total_relevant / (total_relevant + total_irrelevant)` — только по размеченным id;
- `micro_precision_all = total_relevant / total_predicted` — справочно;
- качество и `avg_tokens_per_query` считаются по `queries_completed`; ошибки — отдельно
  (`queries_with_errors`, `failed_tokens`, `total_tokens` остаётся суммой по всем строкам);
- CSV-отчёт содержит колонки `expected_event_ids`, `excluded_event_ids`, `predicted_event_ids`,
  `relevant_event_ids`, `irrelevant_event_ids`, `unknown_event_ids`, токены, `answer`, `error`.

`benchmark_example.json` сокращён до **25 запросов** (15 — с явными `excluded_event_ids`, 10 — позитивных/персональных).
Все запросы только про мероприятия.

### 16.2 Персистентные бенчмарки, карточки и фидбек

- `BenchmarkStore(JsonFileStore[Benchmark])` хранит список бенчмарков в `DATA_DIR/benchmarks_data.json`,
  активный id — в `DATA_DIR/benchmark_state.json`; `Benchmark` = `id, name, cases, created_at, updated_at`.
- API: `GET /api/benchmarks` (список с `active`), `POST /api/benchmarks` (multipart `file` + `name`,
  создаёт и активирует), `GET/POST/DELETE /api/benchmarks/{id}` / `select`, `GET /api/benchmarks/{id}/download`
  (JSON-массив кейсов в формате загрузки), `POST /api/benchmarks/{id}/feedback`
  (`{case_index, event_id, label: "like"|"dislike"}`).
- `like` добавляет id в `expected_event_ids` и убирает из `excluded_event_ids`; `dislike` — наоборот.
  Изменение сохраняется в `BenchmarkStore`; если бенчмарк активен — `BenchmarkRunner.update_cases`
  пересчитывает `relevant/irrelevant/unknown` в уже полученных результатах и метрики (во время активного
  прогона изменение отклоняется `409`).
- `GET /api/benchmark/run` обогащает каждую строку `events` — карточками предсказанных мероприятий
  (`id, title, description, date_time, location, hours, tags, deleted, event_id, verdict =
  relevant|irrelevant|unknown, in_expected, in_excluded`); UI рисует их в раскрывающейся строке с кнопками 👍/👎.
- Вкладка «Бенчмарки»: создание/список/выбор активного/удаление/скачивание JSON; вкладка «Лаборатория»
  использует активный бенчмарк, показывает прогресс, метрики, строки с карточками и кнопкой CSV.

### 16.3 Modular RAG v2 (`modular_v2`)

`CompositeUserIntent.retrieval_strategy` — `naive | hyde | query_rewrite`. Rules-first резолвер выбирает:
- `query_rewrite`, если нужен rewrite (исключения/анафора/неявные предпочтения);
- `hyde`, если нет тегов/направления и нет rewrite-причины (размытый запрос);
- `naive`, если есть явные теги/направление или `target_entities=["article"]`.

`RagPipelineV2` (`rag_system/pipeline_v2.py`, `rag_type="modular_v2"`, default в API/UI):
- `naive` — запрос → embedding → поиск с фильтрами → LLM;
- `query_rewrite` — `QueryRewriter` (с профилем) → поиск по переписанному запросу → LLM;
- `hyde` — `HyDEGenerator` (`rag_system/hyde.py`) генерирует гипотетическое описание идеального мероприятия
  (учитывает профиль/историю, тратит токены через `TokenUsage`), затем ищутся и HyDE-вектор, и исходный запрос;
  результаты объединяются по `event_id` (берётся max score), top_k на стор. Если HyDE недоступен — fallback на `naive`.

### 16.4 Modular RAG v3 (`modular_v3`) — эвристическая сборка промпта + один строгий реврайт

Проблема v2: эмбеддинг «слеп» к «не/без/кроме», а простой rewrite оставлял слово-триггер (спорт/уборка)
в запросе; цепочка классификатор→реврайтер→генератор давала +55-60% токенов.

v3: `extract_constraints` (`rag_system/constraints.py`) детерминированно извлекает core_intent /
positive_constraints / negative_constraints / trigger_words / positive_alternatives / style
(exclusion|anaphora|implicit|naive) / needs_rewrite без единого LLM-вызова. `assemble_rewrite_prompt`
(`rag_system/prompt_assembler.py`) собирает ОДИН строгий системный промпт из трёх шаблонов
(exclusion — с блоком «ВАЖНОЕ ОГРАНИЧЕНИЕ» и списком триггеров на удаление + позитивные альтернативы;
anaphora — с историей диалога; implicit — с интересами профиля и списком шумовых слов).
`RagPipelineV3` (`rag_system/pipeline_v3.py`, `rag_type="modular_v3"`, зарегистрирован в `RAG_TYPE_INFO`
и `rag_pipelines`, доступен в UI-селекторе через `/api/rag-types`) вызывает реврайтер **ровно один раз**
и только при `needs_rewrite==True`, с `max_tokens=100` (`V3_REWRITE_MAX_TOKENS`); классификатор намерений
в критическом пути не вызывается вообще. Fallback: rewriter недоступен / ошибка / пустой ответ →
стратегия `naive`, используется оригинальный запрос, пайплайн не падает. Токены: 0% прироста для прямых
запросов (naive-путь), ~+35-45% в худшем случае (1 rewrite × ~120-150 токенов) — целевое ≤50% соблюдено.

Детальный разрез v3 (поток данных, 3 шаблона, trace «Помоги пожилым, но без физической работы»,
анализ токенов, тесты) — [`specs/modular-rag-v3.md`](specs/modular-rag-v3.md).

Фильтры `filters.tags` применяются на всех стратегиях; при пустом результате — fallback без фильтра и/или на `events`.
`RAG_TYPE_INFO`: `naive`, `modular` (v1), `modular_v2`.


## 15. Выбор RAG-механизма и лаборатория бенчмарков

### 15.1 Выбор механизма RAG

```mermaid
flowchart LR
    Registry["rag_system/registry.py<br/>RAG_TYPE_INFO"] --> API["GET /api/rag-types"]
    API --> ChatSelect["UI: #chatRagType"]
    API --> BenchSelect["UI: #benchRagType"]

    ChatSelect -->|"rag_type в POST .../message"| Server["server.py"]
    BenchSelect -->|"rag_type в POST /api/benchmark/run"| Runner["BenchmarkRunner"]

    Server --> Pipelines{{"rag_pipelines"}}
    Runner --> Pipelines
    Pipelines --> Modular["RagPipeline<br/>rag_type='modular'<br/>intent → analyze → rewrite → search → LLM"]
    Pipelines --> Naive["NaiveRagPipeline<br/>rag_type='naive'<br/>query → embedding → search → LLM"]

    Modular -.-> Base["BaseRagPipeline"]
    Naive -.-> Base
```

- Общий контракт — `rag_system/base.py::BaseRagPipeline.run(query, history=None, top_k=5, usage=None)`.
- `RagPipeline` (`rag_type="modular"`) — существующий модульный пайплайн (раздел 5).
- `NaiveRagPipeline` (`rag_type="naive"`): без классификатора и rewriter; `embedding_client.embed(query, usage)`
  → `Retriever.search(..., targets=["events"])` → `ResponseGenerator.generate(query, docs, [], [], usage)`.
  Результат имеет общую форму: `{rag_type, rewritten_query, search_results, response, token_usage}`
  (у модульного дополнительно `intent`, `analysis`).
- В `server.py` создаётся один раз словарь `rag_pipelines = {"modular": ..., "naive": ...}` (общие
  `embedding_client`, `vector_store`), список метаданных отдаётся `GET /api/rag-types`, выбор делается
  параметром `rag_type` в сообщении чата или в запуске бенчмарка. Неизвестный `rag_type` → `422`.

### 15.2 Бенчмарк: датасет, прогон и метрики

Формат датасета (JSON-массив; шаблон отдаёт `GET /api/benchmark/template`):

```json
[
  {
    "query": "Порекомендуй мне мероприятие для юристов",
    "expected_event_ids": ["<event_id>", "<event_id>"]
  },
  {
    "query": "Порекомендуй мне что-нибудь кроме темы с пожилыми",
    "expected_event_ids": ["<event_id>"]
  }
]
```

Валидация загрузки (`POST /api/benchmark`): `BenchmarkCase` — `query` (непустая строка после trim),
`expected_event_ids` (список строк, пустые/дубликаты удаляются). При ошибках строк возвращается `422`
с `detail = {"message": "Invalid benchmark rows", "errors": [{"row": i+1, "error": ...}]}`.

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> running: POST /api/benchmark/run
    running --> completed: все кейсы обработаны
    running --> failed: непредвиденная ошибка
    completed --> running: новый запуск
    failed --> running: новый запуск
    completed --> idle: POST /api/benchmark (новая загрузка)
    failed --> idle: POST /api/benchmark
```

- `BenchmarkRunner` хранит `cases`, `name` и состояние прогона
  (`status`, `rag_type`, `total`, `completed`, `progress`, `started_at`, `finished_at`, `error`,
  `metrics`, `results`). Доступ к состоянию — под `RLock`.
- `start(rag_type)` проверяет: известный `rag_type` (иначе `BenchmarkError`), загруженный датасет
  (`BenchmarkNotLoadedError` → `422`), отсутствие активного прогона (`BenchmarkAlreadyRunningError` → `409`),
  затем запускает daemon-поток и сразу возвращает snapshot.
- Для каждого кейса: `tracker = TokenUsage()`, `pipeline.run(query=case.query, history=None, top_k=5, usage=tracker)`.
  Исключение кейса не останавливает прогон: строка получает `error`, `response={"text": "ERROR: ...", "events": []}`,
  накопленные токены сохраняются. По завершении всех кейсов вычисляется `metrics`.
- `GET /api/benchmark/run` возвращает snapshot: во время прогона — частичные `results` и `progress`,
  после — `metrics` и полный список строк.
- Перед началом прогона `BenchmarkRunner` один раз получает профиль через `profile_provider`
  (`profile_store.prompt_profile` в `server.py`) и передаёт его в `pipeline.run(..., profile=profile)`.
- Пример заполненного бенчмарка — `benchmark_example.json` в корне репозитория: 100 запросов по
  предоставленному набору из 62 мероприятий (только про мероприятия): юристы, профориентация, финансы,
  программирование/математика, донорство, животные, пожилые, дети, экология, события/спорт/фестивали,
  социальные запросы; много персональных рекомендаций («мне нравится…», «я донор…», «мне близка экология…»)
  и исключений («кроме темы с пожилыми», «кроме юридической темы», «эко без уборки», «эко без уборки и посадки»,
  «не хочу лекции», «не хочу сдавать макулатуру», «не хочу в офис», «донорство, но не в офисе»,
  «пожилым, но без физической работы», «детям, но без спорта», «не хочу спорт», «не хочу фестивали»,
  «не хочу сортировать продукты» и др.).

Строка результата (`benchmark/metrics.py::build_row`):

| Поле | Описание |
|---|---|
| `index` | 1-based номер кейса |
| `query` | Запрос кейса |
| `expected_event_ids` | Валидный набор из бенчмарка |
| `predicted_event_ids` | ID, извлечённые из ответа RAG (`response.events` + UUID в `response.text`), без дублей |
| `relevant_event_ids` | Предсказанные ID, входящие в `expected_event_ids` |
| `irrelevant_event_ids` | Предсказанные ID, не входящие в `expected_event_ids` |
| `answer` | `response.text` |
| `tokens` | `{prompt_tokens, completion_tokens, embedding_tokens, total_tokens, llm_calls, embedding_calls}` |
| `error` | Текст ошибки пайплайна или `null` |

Агрегированные метрики (`compute_metrics`):

- `micro_precision` = `total_relevant_ids / total_predicted_ids` (0.0, если предсказаний нет);
- `total_relevant_ids`, `total_irrelevant_ids`, `total_predicted_ids` — суммы по строкам;
- `total_tokens` = сумма `tokens.total_tokens` по всем строкам (LLM prompt + completion + embeddings);
- `avg_tokens_per_query` = `total_tokens / queries_total` (на один пользовательский запрос, а не на вызов LLM);
- дополнительно: `total_prompt_tokens`, `total_completion_tokens`, `total_embedding_tokens`,
  `total_llm_calls`, `avg_llm_calls_per_query`, `total_embedding_calls`,
  `queries_total`, `queries_completed`, `queries_with_errors`.

### 15.3 Учёт токенов запроса

`shared/llm_client.py::TokenUsage` — per-request трекер (создаётся на каждый запрос/кейс, поэтому вызовы
разных запросов не смешиваются):

| Поле | Источник |
|---|---|
| `prompt_tokens`, `completion_tokens`, `total_tokens` | `usage` ответа `chat.completions.create` |
| `embedding_tokens` | `usage.total_tokens` (или `prompt_tokens`) ответа `embeddings.create` |
| `llm_calls` | число вызовов `chat_completion` (инкремент перед запросом) |
| `embedding_calls` | число вызовов `EmbeddingClient.embed` с переданным трекером |

Трекер прокидывается: `RagPipeline.run(usage)`/`NaiveRagPipeline.run(usage)` →
`classifier.classify(..., usage)`, `QueryRewriter.rewrite(..., usage)`, `embedding_client.embed(..., usage)`,
`ResponseGenerator.generate(..., usage)`; все они передают его в `chat_completion(..., usage=...)`.
Итог возвращается в `result["token_usage"]` (метод `TokenUsage.to_dict()`), сохраняется в
`ChatMessage.usage` для assistant-сообщений и в `row.tokens` бенчмарка. Учитываются все обращения к LLM
внутри одного пользовательского запроса (у модульного RAG — классификация, rewrite при необходимости,
генерация; у наивного — генерация) плюс embeddings.







Вводная по v2: [specs/modular-rag-v2.md](specs/modular-rag-v2.md).
