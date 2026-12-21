# Volunteer RAG Experimental Stand

Экспериментальный стенд волонтёрской платформы: CRUD мероприятий с векторной индексацией в Qdrant,
классификация намерений и RAG-чат (модульный и наивный механизмы), профиль пользователя,
лаборатория бенчмарка с метриками и учётом токенов.

Основные возможности:

- мероприятия: JSON-хранилище, семантический поиск через Qdrant, импорт/seed/шаблон JSON;
- ИИ-чат с историей диалога и **выбором RAG-механизма**:
  - `naive` — запрос → эмбеддинг → векторный поиск → LLM;
  - `modular` — классификатор намерения → анализ → rewrite запроса (с профилем) → поиск → LLM;
- профиль пользователя (интересы + «о себе») в `/api/profile`; используется модульным RAG при переписывании запросов,
  в том числе при исключении тем (если исключаемая тема в профиле/«о себе» — она убирается из промпта);
- ответы с мини-карточками мероприятий (`event_ids` из финальной генерации + данные из EventStore);
- лаборатория бенчмарка: шаблон → загрузка → фоновый прогон по выбранному RAG → микро-точность + токены;
- сквозной учёт токенов запроса (prompt/completion/embedding, вызовы LLM/embeddings) в чате и бенчмарке;
- инкрементальная индексация при старте: векторизуются только события без точки в Qdrant.

Детальная архитектура — [`specs/architecture.md`](specs/architecture.md).
Пример заполненного бенчмарка на 100 запросов — [`benchmark_example.json`](benchmark_example.json).

## Стек

| Область | Технологии |
|---|---|
| API | Python 3.12+, FastAPI, uvicorn, Pydantic v2 |
| LLM / embeddings | OpenAI-совместимый API cloud.ru (`GigaChat/GigaChat-4-708B-A41`, `ai-sage/Giga-Embeddings-instruct-3B`) |
| Векторный индекс | Qdrant (коллекция `events`, 2048-dim, cosine; id = event id из JSON-хранилища) |
| Данные | JSON-файлы в `DATA_DIR` (`events_data.json`, `chats_data.json`, `profile_data.json`) |
| Frontend | один `static/index.html` (JS/CSS инлайн, без сборки) |
| Развёртывание | Docker, docker-compose |
| Тесты | pytest (`python -m pytest -q`, без сети/Qdrant/API-ключа) |

## Архитектура компонентов

```mermaid
graph TB
    Browser["static/index.html<br/>SPA: события · чат · профиль · лаборатория"]
    Browser -->|HTTP API / static| Server["FastAPI server.py<br/>маршруты, lifespan, TokenUsage, сериализация карточек"]

    subgraph Dom["Доменные модули"]
        Ev["event_store<br/>Event/EventStore, EmbeddingClient, QdrantVectorStore"]
        Ch["chat_store<br/>ChatSession/ChatMessage, usage+event_ids"]
        Pr["profile_store<br/>UserProfile(interests+about), prompt_profile"]
        Rg["rag_system<br/>BaseRagPipeline, RagPipeline(modular), NaiveRagPipeline(naive), registry RAG_TYPE_INFO, analyzer/rewriter/retriever/generator"]
        Bm["benchmark<br/>models, metrics, BenchmarkRunner(фоновый прогон+профиль)"]
    end

    Server --> Ev
    Server --> Ch
    Server --> Pr
    Server --> Rg
    Server --> Bm
    Bm --> Rg

    Qdrant[("Qdrant events<br/>2048-dim cosine<br/>id точки = event.id")]
    Cloud[("cloud.ru<br/>GigaChat LLM + Giga-Embeddings")]
    Files[("DATA_DIR/*.json<br/>events_data · chats_data · profile_data")]

    Ev -->|"upsert/existing_ids/delete/search/count"| Qdrant
    Rg -->|"embed(text, usage)"| Cloud
    Rg -->|"chat_completion(usage)"| Cloud
    Ev --> Files
    Ch --> Files
    Pr --> Files
    Browser -->|usage/events карточки| Ch
```

Выбор RAG при запросе:

```mermaid
flowchart LR
    UI["UI селекторы<br/>#chatRagType / #benchRagType"] -->|"rag_type в body"| Route["POST /api/chats/{id}/message<br/>POST /api/benchmark/run"]
    Registry["GET /api/rag-types"] --> UI
    Route --> Pipelines{{"rag_pipelines: naive | modular"}}
    Route -->|unknown rag_type| Err["422 Unknown rag_type"]

    Pipelines --> Naive["NaiveRagPipeline<br/>query → embed(usage) → Retriever(events) → ResponseGenerator"]
    Pipelines --> Modular["RagPipeline<br/>Classifier(usage) → analyze_intent → QueryRewriter(profile, usage) → Retriever → ResponseGenerator"]

    run["BenchmarkRunner.start(rag_type)"] -->|"profile_provider() при старте"| Modular
    run -->|"profile_provider() при старте"| Naive

    Modular --> Base["BaseRagPipeline.run(query, history, top_k, usage, profile)"]
    Naive --> Base
```

Полный разбор модулей и контрактов — [`specs/architecture.md`](specs/architecture.md), полный HTTP-контракт —
[`API.md`](API.md).

## Быстрый старт

Локально:

```bash
python -m pip install -r requirements.txt
$env:DATA_DIR = "./data"          # PowerShell; bash/macOS: export DATA_DIR=./data
$env:QDRANT_URL = "http://localhost:6333"
$env:CLOUD_API_KEY = "..."        # без ключа — деградированный режим (mock LLM/embeddings)
uvicorn server:app --reload --port 8000
```

Открыть http://localhost:8000 (вкладки «Мероприятия», «ИИ-чат», «Профиль», «Лаборатория»).

### Docker

```bash
docker compose up --build
```

Сервисы:

- `volunteer-rag` — uvicorn на `:8000`;
- `qdrant` — Qdrant на `:6333`, volume `qdrant_data`;
- `CLOUD_API_KEY` берётся из `.env`/окружения;
- `DATA_DIR=/app/data`, `QDRANT_URL=http://qdrant:6333`.

Без `CLOUD_API_KEY` контейнер поднимается; LLM/embeddings деградируют (mock-классификация,
fallback-ответы, `embed` → `None`, `/api/search` может отвечать 503).

### Переменные окружения

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `CLOUD_API_KEY` | Ключ cloud.ru для LLM и embeddings | — (деградированный режим) |
| `QDRANT_URL` | URL Qdrant | `http://localhost:6333` |
| `DATA_DIR` | Каталог JSON-хранилищ (`events_data.json`, `chats_data.json`, `profile_data.json`) | `/app/data` |

`.env.example` содержит только `CLOUD_API_KEY`.

## API (кратко)

Полный справочник (поля, статусы, примеры, карточки событий, токены, лаборатория) — [`API.md`](API.md).

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/` | Веб-интерфейс |
| `*` | `/api/events*` | CRUD мероприятий; при изменении `title/description/location/tags` — переиндексация, удаление точки — best-effort |
| `POST` | `/api/search` | Семантический поиск по событиям (503, если embedding недоступен) |
| `GET` | `/api/health` | Статус, счётчики событий/точек, `embedding: enabled/disabled` |
| `GET/POST` | `/api/template`, `/api/import`, `/api/seed` | Шаблон импорта, пакетный JSON-импорт, демо-seed |
| `GET` | `/api/rag-types` | Список RAG-механизмов (`naive`, `modular`) |
| `GET/PUT` | `/api/profile` | Профиль (интересы — коды тегов + «о себе») |
| `*` | `/api/chats*` | Сессии, сообщения; `POST .../message` принимает `rag_type` |
| `GET/POST` | `/api/benchmark/template`, `/api/benchmark` | Шаблон и загрузка бенчмарка (multipart) |
| `GET/POST` | `/api/benchmark/run` | Фоновый прогон; `GET` отдаёт прогресс/метрики/результаты |

Полная таблица, контракты и форматы ошибок — в [`specs/architecture.md`](specs/architecture.md).

## Веб-интерфейс

- **Мероприятия**: CRUD, пагинация, семантический поиск, скачивание шаблона, пакетный импорт JSON
  (вывод `created/skipped/errors`).
- **ИИ-чат**: сессии с авто-заголовком; селектор «RAG-механизм» (`#chatRagType` из `/api/rag-types`, default `modular`);
  под ответом ассистента — расход токенов запроса и мини-карточки мероприятий из `EventStore` (для удалённых —
  карточка «Мероприятие недоступно», `deleted: true`).
- **Профиль** (`#profileInterests`, `#profileAbout`): `GET/PUT /api/profile`, персистентность в `DATA_DIR/profile_data.json`,
  прокидывается в модульный RAG (интересы — русские метки) и в бенчмарк-раннер.
- **Лаборатория**:
  1. «Шаблон» — скачать пример (`/api/benchmark/template`); в корне репозитория есть `benchmark_example.json`;
  2. «Загрузить» — multipart на `/api/benchmark` (`{query, expected_event_ids}`; валидация построчно);
  3. выбрать `rag_type` → «Прогнать датасет» (`POST /api/benchmark/run`) — фоновый поток с прогресс-баром;
  4. метрики: `micro_precision`, всего токенов, токены на запрос, число вызовов LLM; таблица результатов
     с раскрываемыми деталями по строке (ID, релевантные/нерелевантные, токены, ошибка, полный ответ RAG).

## Выбор RAG и учёт токенов

- Контракт пайплайнов: `rag_system/base.py::BaseRagPipeline.run(query, history, top_k, usage, profile)`.
- `RagPipeline` (`rag_type="modular"`) и `NaiveRagPipeline` (`rag_type="naive"`) создаются один раз в `server.py`
  с общими `embedding_client`/`vector_store`; метаданные механизмов — `rag_system/registry.py` и `GET /api/rag-types`.
- Неизвестный `rag_type` в чате/бенчмарке → 422.
- `TokenUsage` (`shared/llm_client.py`) — per-request трекер: prompt/completion/embedding токены и число вызовов
  LLM/embeddings. Передаётся в классификатор → rewriter → embedding → генератор; результат `result["token_usage"]`
  сохраняется в `ChatMessage.usage` и `row.tokens` бенчмарка. Один пользовательский запрос учитывает все
  обращения модульного RAG внутри (классификация, rewrite, генерация) + embeddings.
- Rewriter при `reason="recommend_with_exclusions"` получает блок профиля (`интересы`/`о себе`) и инструкцию
  исключать тему; если она упомянута в профиле/«о себе» — убрать её из формулировки
  (`rag_system/query_rewriter.py`).

## Бенчмарк: формат и метрики

```json
[
  {
    "query": "Порекомендуй мне мероприятие для юристов",
    "expected_event_ids": ["<event_id>"]
  },
  {
    "query": "Порекомендуй мне что-нибудь кроме темы с пожилыми",
    "expected_event_ids": ["<event_id>", "<event_id>"]
  }
]
```

- Релевантные id берутся из финальной генерации (`response["events"]` + UUID в `response["text"]`), без дублей.
- Релевантность: предсказанный id входит в `expected_event_ids` → релевантен, иначе нерелевантен.
- `micro_precision = total_relevant / total_predicted` (0.0 при пустых предсказаниях);
  `total_tokens` — сумма токенов всех строк (prompt + completion + embedding);
  `avg_tokens_per_query = total_tokens / queries_total` — на один пользовательский запрос, а не на вызов LLM.

## Структура (ядро)

```text
server.py                      # FastAPI: события, поиск, чат, профиль, лаборатория, lifespan (инкрементальный старт)
static/index.html              # SPA: события + чат + профиль + лаборатория
shared/                        # llm_client (TokenUsage), text_utils, JsonFileStore
event_store/                   # Event, EventStore, EmbeddingClient, QdrantVectorStore (+ existing_ids)
chat_store/                    # ChatSession/ChatMessage (+ usage, event_ids), авто-заголовок
profile_store/                 # UserProfile (интересы + about), ProfileStore(prompt_profile)
intent_classifier/             # CompositeUserIntent, GigaChatIntentClassifier, CLI
rag_system/                    # BaseRagPipeline, RagPipeline, NaiveRagPipeline, RAG_TYPE_INFO, analyzer/rewriter/retriever/generator
benchmark/                     # BenchmarkCase/template, metrics, BenchmarkRunner (фоновый прогон)
specs/architecture.md          # детальная архитектура (модули, диаграммы, контракты, деградация, тесты)
specs/intent-classifier.md     # отдельно про модуль классификации намерения
benchmark_example.json         # 100 запросов по предоставленному набору (62 мероприятия)
Dockerfile / docker-compose.yml
pyproject.toml / requirements.txt / .env.example
```

## Тесты и проверка

```bash
python -m pytest -q
python -m compileall -q shared event_store chat_store profile_store rag_system benchmark server.py
```

Тесты не требуют сети, Qdrant и API-ключа (фейковый Qdrant, включая `existing_ids`; offline LLM-клиенты).
Покрытие: intent-модели, классификатор, `TokenUsage`/чат-usage, события/чаты/профиль, модульный и наивный RAG,
промпт rewrite с профилем/исключениями, бенчмарк (метрики/runner/передача профиля), API-смоук
(CRUD/поиск/422/шаблон/импорт/seed, чат с `rag_type`, профиль, карточки мероприятий в сообщениях,
инкрементальная индексация при старте, шаблон/загрузка/прогон бенчмарка).

## Известные ограничения

- нет аутентификации/rate limiting; JSON-запись не атомарна; состояние в памяти процесса — несколько воркеров
  рассинхронизируются;
- бенчмарк (датасет/состояние/результаты) — в памяти процесса; после рестарта нужно загружать снова;
- `QdrantVectorStore.init_collection/upsert/search` не обёрнуты в try/except: при недоступном Qdrant возможен
  500 на старте/поиске/создании события (`delete`/health — best-effort);
- `articles`/`projects` — заглушки `MockStore`;
- `VECTOR_SIZE = 2048` захардкожен; смена embedding-модели требует пересоздания коллекции;
- промпты и модели — константы в коде;
- токены считаются по `usage` из OpenAI-совместимого ответа; если провайдер не вернул `usage` — 0
  (число вызовов LLM при этом фиксируется);
- `ChatMessage` хранит `event_ids` как есть; карточки строятся по текущему `EventStore`
  (удалённые события — карточка-заглушка `deleted: true`).

## Лицензия

Экспериментальный стенд для НИР; лицензия не указана.
