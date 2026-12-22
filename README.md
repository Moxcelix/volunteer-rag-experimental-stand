# Volunteer RAG Experimental Stand

Экспериментальный стенд волонтёрской платформы: CRUD мероприятий с векторной индексацией в Qdrant,
классификация намерений и RAG-чат (модульный и наивный механизмы), профиль пользователя,
лаборатория бенчмарка с метриками и учётом токенов.

Основные возможности:

- мероприятия: JSON-хранилище, семантический поиск через Qdrant, импорт/seed/шаблон JSON;
- ИИ-чат с историей диалога и **выбором RAG-механизма**:
  - `naive` — запрос → эмбеддинг → векторный поиск → LLM;
  - `modular` — классификатор намерения → анализ → rewrite запроса (с профилем) → поиск → LLM;
  - `modular_v2` — классификатор намерения → маршрут `naive` / `HyDE` / `query_rewrite` → поиск → LLM;
- профиль пользователя (интересы + «о себе») в `/api/profile`; используется модульным RAG при переписывании запросов,
  в том числе при исключении тем (если исключаемая тема в профиле/«о себе» — она убирается из промпта);
- ответы с мини-карточками мероприятий (`event_ids` из финальной генерации + данные из EventStore);
- лаборатория бенчмарка: персистентные бенчмарки (подходящие `expected_event_ids` и неподходящие
  `excluded_event_ids`), фоновый прогон, карточки мероприятий в результатах с 👍/👎-фидбеком, который
  корректирует активный бенчмарк, и скачивание скорректированного JSON;
- сквозной учёт токенов запроса (prompt/completion/embedding, вызовы LLM/embeddings) в чате и бенчмарке;
- инкрементальная индексация при старте: векторизуются только события без точки в Qdrant.

Детальная архитектура — [`specs/architecture.md`](specs/architecture.md);
**разрез Modular RAG v2** — [`specs/modular-rag-v2.md`](specs/modular-rag-v2.md);
**Modular RAG v3 (эвристическая сборка промпта + один строгий реврайт, max_tokens=100, fallback на оригинал)** — [`specs/modular-rag-v3.md`](specs/modular-rag-v3.md);
пример бенчмарка — [`benchmark_example.json`](benchmark_example.json).
Пример заполненного бенчмарка на 25 запросов (подходящие + неподходящие id) — [`benchmark_example.json`](benchmark_example.json).
Второй 100-кейсовый бенчмарк с большим количеством хитрых «кроме/не» и персональных формулировок — [`benchmark_tricky_100.json`](benchmark_tricky_100.json): 100 запросов, ≥50 с непустым `excluded_event_ids`.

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

Открыть http://localhost:8000 (вкладки «Мероприятия», «ИИ-чат», «Профиль», «Бенчмарки», «Лаборатория»).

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
| `GET` | `/api/rag-types` | Список RAG-механизмов (`naive`, `modular`, `modular_v2`) |
| `GET/PUT` | `/api/profile` | Профиль (интересы — коды тегов + «о себе») |
| `*` | `/api/chats*` | Сессии, сообщения; `POST .../message` принимает `rag_type` (default `modular_v2`) |
| `GET/POST` | `/api/benchmark/template`, `/api/benchmark` | Шаблон и загрузка бенчмарка (multipart, создаёт и активирует) |
| `GET/POST/DELETE` | `/api/benchmarks*` | Список/создание/выбор/удаление персистентных бенчмарков |
| `POST` | `/api/benchmarks/{id}/feedback` | 👍/👎 по карточке: правит `expected_event_ids`/`excluded_event_ids` |
| `GET` | `/api/benchmarks/{id}/download`, `/api/benchmark/download` | Скачать скорректированный бенчмарк (JSON) |
| `GET/POST` | `/api/benchmark/run` | Фоновый прогон; `GET` отдаёт прогресс/метрики/результаты с карточками |

Полная таблица, контракты и форматы ошибок — в [`specs/architecture.md`](specs/architecture.md).

## Веб-интерфейс

- **Мероприятия**: CRUD, пагинация, семантический поиск, скачивание шаблона, пакетный импорт JSON
  (вывод `created/skipped/errors`).
- **ИИ-чат**: сессии с авто-заголовком; селектор «RAG-механизм» (`#chatRagType` из `/api/rag-types`, default `modular_v2`);
  под ответом ассистента — расход токенов запроса и мини-карточки мероприятий из `EventStore` (для удалённых —
  карточка «Мероприятие недоступно», `deleted: true`).
- **Профиль** (`#profileInterests`, `#profileAbout`): `GET/PUT /api/profile`, персистентность в `DATA_DIR/profile_data.json`,
  прокидывается в модульный RAG (интересы — русские метки) и в бенчмарк-раннер.
- **Бенчмарки**: создание из JSON (с названием), список сохранённых, выбор активного, скачивание JSON и удаление.
  Бенчмарки хранятся в `DATA_DIR/benchmarks_data.json`, активный id — в `benchmark_state.json`.
- **Лаборатория**:
  1. «Шаблон» — скачать пример (`/api/benchmark/template`); в корне репозитория есть `benchmark_example.json` (25 запросов);
  2. «Загрузить» — multipart на `/api/benchmark` (`{query, expected_event_ids, excluded_event_ids}`; валидация построчно);
  3. выбрать `rag_type` → «Прогнать датасет» (`POST /api/benchmark/run`) — фоновый поток с прогресс-баром;
  4. метрики: `micro_precision` (по размеченным id: подходящие/неподходящие), всего токенов, токены на запрос,
     ошибки; таблица результатов с раскрываемыми деталями по строке (подходящие/неподходящие/предсказанные/
     релевантные/нерелевантные/неразмеченные ID, токены, ошибка, полный ответ RAG) и карточками мероприятий;
  5. у каждой карточки 👍/👎 — `POST /api/benchmarks/{id}/feedback` добавляет id в подходящие/неподходящие
     активного бенчмарка (списки взаимоисключающие), результаты и метрики пересчитываются;
  6. «⬇️ CSV» — скачать текущий отчёт прогона `/api/benchmark/csv`; «⬇️ JSON» — скачать скорректированный
     бенчмарк (`/api/benchmarks/{id}/download`).

## Выбор RAG и учёт токенов

- Контракт пайплайнов: `rag_system/base.py::BaseRagPipeline.run(query, history, top_k, usage, profile)`.
- `RagPipeline` (`modular`), `RagPipelineV2` (`modular_v2`, default) и `NaiveRagPipeline` (`naive`) создаются один раз
  в `server.py` с общими `embedding_client`/`vector_store`; метаданные механизмов — `rag_system/registry.py`
  и `GET /api/rag-types`.
- `modular_v2` после классификатора намерения выбирает стратегию: `query_rewrite` (исключения/анафора/неявные
  предпочтения), `hyde` (размытый запрос без явного направления — HyDE-описание + исходный запрос, результаты
  объединяются), `naive` (прямой запрос с явной темой/тегами). Если HyDE недоступен — fallback на `naive`.
- Неизвестный `rag_type` в чате/бенчмарке → 422.
- `TokenUsage` (`shared/llm_client.py`) — per-request трекер: prompt/completion/embedding токены и число вызовов
  LLM/embeddings. Передаётся в классификатор → rewriter → embedding → генератор; результат `result["token_usage"]`
  сохраняется в `ChatMessage.usage` и `row.tokens` бенчмарка. Один пользовательский запрос учитывает все
  обращения модульного RAG внутри (классификация, rewrite, генерация) + embeddings.
- Rewriter при `reason="recommend_with_exclusions"` получает блок профиля (`интересы`/`о себе`) и инструкцию
  исключать тему; если она упомянута в профиле/«о себе» — убрать её из формулировки
  (`rag_system/query_rewriter.py`).
- Классификатор сам решает, нужен ли rewrite: поля `needs_query_rewrite`/`rewrite_reason` в
  `CompositeUserIntent` (analyzer уважает `false`, fallback на legacy-эвристику только если поле не передано).
  Сейчас классификатор **rules-first**: `intent_classifier/features.py` извлекает теги/исключения/анафору/OOS,
  `resolver.py` делает выводы в коде; LLM (короткий плоский JSON) вызывается только для неоднозначных запросов
  и при ошибке/429 откатывается к правилам.
  Также классификатор извлекает `filters.tags` (5 направлений: `tag_eco_1`, `tag_soc_1`, `tag_evn_1`,
  `tag_int_1`, `tag_don_1`); pipeline передаёт их в Qdrant как `MatchAny`-фильтр, а при пустом результате
  повторяет поиск без фильтра и/или по `events` (сейчас тестируются только мероприятия).

## Бенчмарк: формат и метрики

```json
[
  {
    "query": "Порекомендуй мне что-нибудь кроме темы с пожилыми",
    "expected_event_ids": ["<подходящий_id>", "<подходящий_id>"],
    "excluded_event_ids": ["<неподходящий_id>"]
  }
]
```

- Релевантные id берутся из финальной генерации (`response["events"]` + UUID в `response["text"]`), без дублей.
- Предсказанный id из `expected_event_ids` → релевантный; из `excluded_event_ids` → нерелевантный;
  id вне обоих списков → `unknown_event_ids` (не штрафуется, но отображается).
- `micro_precision = total_relevant / (total_relevant + total_irrelevant)` — по размеченным предсказаниям;
  `micro_precision_all = relevant / all_predicted` — справочно; `unknown_prediction_rate` — доля неразмеченных.
- Качество считается по `queries_completed`; ошибки выводятся отдельно (`queries_with_errors`, `failed_tokens`),
  `avg_tokens_per_query = total_tokens_completed / queries_completed`;
  `total_tokens` — сумма токенов всех строк (prompt + completion + embedding).

## Структура (ядро)

```text
server.py                      # FastAPI: события, поиск, чат, профиль, бенчмарки, лаборатория, lifespan
static/index.html              # SPA: события + чат + профиль + бенчмарки + лаборатория
shared/                        # llm_client (TokenUsage), text_utils, JsonFileStore
event_store/                   # Event, EventStore, EmbeddingClient, QdrantVectorStore (+ existing_ids)
chat_store/                    # ChatSession/ChatMessage (+ usage, event_ids), авто-заголовок
profile_store/                 # UserProfile (интересы + about), ProfileStore(prompt_profile)
intent_classifier/             # features (правила), resolver, CompositeUserIntent, GigaChatIntentClassifier, CLI
rag_system/                    # BaseRagPipeline, RagPipeline, RagPipelineV2 (+HyDE), NaiveRagPipeline, registry, analyzer/rewriter/retriever/generator
benchmark/                     # models (Benchmark/Case), store, metrics, runner (фоновый прогон), CSV
specs/architecture.md          # детальная архитектура (модули, диаграммы, контракты, деградация, тесты)
specs/intent-classifier.md     # отдельно про модуль классификации намерения
benchmark_example.json         # 25 запросов с подходящими/неподходящими id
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
