# API Reference — Volunteer RAG Experimental Stand

Документ описывает **текущий** HTTP API (`server.py`). Полная архитектура модулей, хранилищ и RAG —
[`specs/architecture.md`](specs/architecture.md), краткий обзор и диаграммы — [`README.md`](README.md).

В этом документе:

- [Общие правила](#общие-правила)
- [События](#события)
- [Поиск, seed, import/template](#поиск-seed-importtemplate)
- [RAG-механизмы и профиль](#rag-механизмы-и-профиль)
- [Чат](#чат)
- [Бенчмарк-лаборатория](#бенчмарк-лаборатория)
- [Коды ошибок](#коды-ошибок)
- [Примеры](#примеры)

## События

### `POST /api/events` — создать событие

Запрос:

| Поле | Тип | Обязательность | Ограничения |
|---|---|---|---|
| `title` | string | да | 1..200 символов |
| `description` | string | нет | 0..10000, default `""` в модели |
| `date_time` | string ISO-8601 \| null | нет | default `null` (в JSON — строка ISO или `null`) |
| `location` | string | нет | 0..500, default `""` |
| `hours` | integer | нет | `>= 0`, default `0` |
| `participation_limit` | integer | нет | `>= 1`, default `10` |
| `participation_count` | integer | нет | `>= 0`, default `0` |
| `tags` | array[string] | нет | default `[]`; минимум 1 тег в финале; только `VALID_TAGS`; дубликаты удаляются с сохранением порядка |

Пример запроса:

```json
{
  "title": "Посадка саженцев",
  "description": "Высадим деревья в городском сквере.",
  "date_time": "2026-04-25T09:30:00",
  "location": "Сквер имени Пушкина",
  "hours": 4,
  "participation_limit": 30,
  "tags": ["tag_eco_1"]
}
```

Ответ:

- `201` — `{"id": "<uuid>", "message": "Event created and vectorized"}`.
- `422` — невалидное тело (в том числе пустой `tags`/плохой тег/длина полей).

Побочный эффект: `EventStore.create(event)` → `events_data.json`, затем
`vector_db.upsert(doc_id=event.id, vector, metadata=event.vector_payload())`. Если embedding недоступен —
событие сохраняется в JSON, вектор не записывается (warning в лог).

### `GET /api/events?page=&page_size=` — список

Ответ `200`:

```json
{
  "items": [
    {
      "id": "...",
      "title": "...",
      "description": "...",
      "date_time": "2026-04-25T09:30:00",
      "location": "...",
      "hours": 4,
      "participation_limit": 30,
      "participation_count": 0,
      "tags": ["tag_eco_1"]
    }
  ],
  "total": 1,
  "page": 1,
  "page_size": 10,
  "total_pages": 1
}
```

- `422` — `page < 1` или `page_size` вне `1..100` (ограничения FastAPI `Query`).
- Пустая база: `items: []`, `total: 0`.

### `GET /api/events/{event_id}` — одно событие

- `200` — один объект события (поля как в `items` выше).
- `404` — `{"detail": "Event not found"}`.

### `PUT /api/events/{event_id}` — частичное обновление

Тело: все поля опциональны (`title/description/date_time/location/hours/participation_limit/participation_count/tags`),
ограничения те же, что при создании; пустое тело валидно.

- `200` — `{"id": "...", "message": "Event updated"}` или `{"id": "...", "message": "No changes"}`.
- `404` — `Event not found`.
- `422` — невалидные поля (например `tags: ["bad_tag"]`; такой запрос **не** портит хранимое событие).

Побочный эффект: обновлённое событие перепроверяется `Event.model_validate({текущий словарь, **updates})`.
Если в `updates` есть любое из `VECTOR_FIELDS` (`title`, `description`, `location`, `tags`) — событие
векторизуется и `upsert` в Qdrant (id точки = `event.id`, старая точка заменяется). Иначе точка не трогается.

### `DELETE /api/events/{event_id}`

- `200` — `{"id": "...", "message": "Event deleted"}`.
- `404` — `Event not found`.

Порядок: удаление из JSON, затем `vector_db.delete(id)` (best-effort: ошибка Qdrant логируется, возвращается `False`,
HTTP-ответ остаётся 200).

### Модель события (JSON-контракт)

| Ключ JSON | Тип | По умолчанию | Примечание |
|---|---|---|---|
| `id` | string(UUID) | генерируется при создании | ключ точки Qdrant и `event_id` в поиске |
| `title` | string | — | 1..200 |
| `description` | string | `""` | 0..10000 |
| `date_time` | string \| null | — | ISO-8601; `null` допустим |
| `location` | string | `""` | 0..500 |
| `hours` | int | `0` | `>= 0` |
| `participation_limit` | int | `10` | `>= 1` |
| `participation_count` | int | `0` | `>= 0` |
| `tags` | string[] | — | минимум 1, только `VALID_TAGS`, дедупликация |
| `participation_count` при импорте-шаблоне | int | `0` | в `/api/template` добавляется принудительно |

## Поиск, seed, import/template

### `POST /api/search` — семантический поиск

Запрос (`application/json`):

| Поле | Тип | Default | Ограничения |
|---|---|---|---|
| `query` | string | — | обязательно |
| `top_k` | int | `5` | `1..50` |

Ответ `200` — массив (может быть пустым):

```json
[
  {
    "event_id": "<uuid>",
    "title": "Название из payload или EventStore",
    "location": "Место из EventStore",
    "score": 0.9123,
    "tags": ["tag_eco_1"]
  }
]
```

Поведение:

1. `embedding_client.embed(body.query, usage=None)` → `None` ⇒ `503 {"detail": "Embedding service unavailable"}`.
2. `vector_db.search(vector, top_k)` → список `(score, payload)` (Qdrant `events`, cosine).
3. Для каждого хита `EventStore.get(payload.event_id)`; «висячие» точки, события которых уже удалены из JSON,
   пропускаются.
4. `score` округляется до 4 знаков; `title`/`tags` берутся из payload, а при отсутствии — из события;
   `location` — из события.
5. `422` — невалидное тело.

Замечание: путь **не** обёрнут в try/except — сетевые ошибки Qdrant дают `500`.

### `GET /api/template` — шаблон импорта

`200` — JSON-массив из первых 3 `SAMPLE_EVENTS` (поля события) + обязательное `"participation_count": 0`.
Пример элемента:

```json
{
  "id": "<uuid>",
  "title": "Посадка саженцев в городском сквере",
  "description": "…",
  "date_time": "2026-04-25T09:30:00",
  "location": "Сквер имени Пушкина",
  "hours": 4,
  "participation_limit": 30,
  "participation_count": 0,
  "tags": ["tag_eco_1"]
}
```

### `POST /api/import` — пакетный импорт

- `multipart/form-data`, единственное поле `file` (JSON-файл).
- Содержимое декодируется UTF-8 и парсится `json.loads`.
- Ожидается **массив** объектов события.
- Построчная обработка:
  - `Event.from_dict(item)` (`Event.model_validate(dict(item))`) — ошибки не мутируют входной словарь;
  - ошибка строки → `{"row": i+1, "error": "<текст>"}`;
  - дедупликация по `title`: `existing_titles` собираются из стора + уже созданные в этом импорте → `skipped += 1`;
  - успешные → `store.create(event)` + векторизация, `created += 1`.

Ответ `200`:

```json
{
  "created": 1,
  "skipped": 1,
  "errors": 1,
  "error_details": [
    {"row": 3, "error": "…первая ошибка…"}
  ]
}
```

- `error_details` — максимум первые 10 ошибок.
- `422` (текст в `detail`):
  - `"Invalid JSON: …"` (JSONDecodeError);
  - `"Failed to read file: …"` (ошибка чтения тела);
  - `"JSON must be an array of event objects"` (не массив).
- Отсутствующий `file` даёт FastAPI-`422` (обязательный `UploadFile`).

### `POST /api/seed`

- `201` `{"message": "Seeded 4 events", "count": 4}` — только если `EventStore.count() == 0`, затем `created += 1`;
  каждый добавляется и векторизуется.
- `201` `{"message": "Store already has N events, skipping seed."}` — стор не пуст, ничего не создаёт.

## RAG-механизмы и профиль

### `GET /api/rag-types`

`200` — массив метаданных выбора механизма (реестр `rag_system/registry.py`):

```json
[
  {"id": "naive", "title": "Naive RAG", "description": "Запрос → эмбеддинг → поиск → LLM (без классификации намерения)"},
  {"id": "modular", "title": "Modular RAG", "description": "Классификация намерения → анализ → rewrite → поиск → LLM"},
  {"id": "modular_v2", "title": "Modular RAG v2", "description": "Rules-first намерение → naive / HyDE / query-rewriting → поиск → LLM"},
  {"id": "modular_v3", "title": "Modular RAG v3", "description": "Эвристическая сборка промпта → один строгий LLM-реврайт (max_tokens=100, без классификатора) → векторный поиск по «чистому» запросу + fallback на оригинал → LLM"}
]
```

UI заполняет `#chatRagType`/`#benchRagType` и дефолт — `modular`.

### `GET /api/profile` / `PUT /api/profile`

`GET /api/profile` → `200`:

```json
{"interests": ["tag_eco_1"], "about": "Люблю экологические проекты"}
```

`PUT /api/profile` (JSON) → `200` тот же объект:

| Поле | Тип | Ограничения |
|---|---|---|
| `interests` | string[] | коды из `VALID_TAGS` (пусто допустимо), дубликаты удаляются |
| `about` | string | 0..4000, `strip()` по краям (пустая строка допустима) |

- `422` — невалидное тело / невалидный код интереса (например `["bad_tag"]`).
- Файл: `DATA_DIR/profile_data.json` (единичный объект, `ProfileStore`).
- Профиль используется: модульным RAG при переписывании запросов (`recommend_with_exclusions`,
  `implicit_preferences`, `dialogue_history_required`), и бенчмарк-раннером (`profile_provider`
  в `BenchmarkRunner`), и в чате берётся из `profile_store.prompt_profile()` для каждого запроса
  (per-request `TokenUsage` — отдельный, поэтому запросы/пользователи не смешивают токены).

## Чат

Общие замечания:

- `ChatMessageResponse` (и `message` в сессии) — `usage`/`event_ids`/`events` присутствуют всегда:
  - user: `usage: null`, `event_ids: []`, `events: []`;
  - assistant: `usage` — словарь `TokenUsage.to_dict()`, `event_ids` — релевантные id из финальной генерации,
    `events` — карточки из `EventStore`.
- `ChatMessageRequest.session_id` из body не используется — идентификатор берётся из path.

### `POST /api/chats`

`201` `{"id": "<uuid>", "title": "Новый чат"}`. Ошибок нет.

### `GET /api/chats`

`200` — список сортированный по времени последнего изменения как в `ChatStore.get_all()`, каждый:

```json
{"id": "...", "title": "...", "message_count": 2, "updated_at": "2026-...T..."}
```

### `GET /api/chats/{session_id}`

- `200` `ChatMessageResponse`:
  `{"session_id", "title", "messages": [{"role","content","timestamp","usage","event_ids","events"}]}`.
- `404` — `{"detail": "Chat session not found"}`.

### `POST /api/chats/{session_id}/message`

Тело:

| Поле | Тип | Default | Смысл |
|---|---|---|---|
| `session_id` | Optional[string] | null | игнорируется, id из path |
| `content` | string | — | текст запроса (URL-encoding не требуется) |
| `rag_type` | string | `"modular"` | `naive`/`modular`; неизвестный → `422` |

Ответ `200` — `ChatMessageResponse` (с последним assistant-сообщением с `usage/event_ids/events`).

- `404` — `"Chat session not found"`.
- `422` — невалидное тело / `"Unknown rag_type: …"`.

Внутренний поток (для понимания latency/токенов):

1. история **до** нового сообщения: `[(m.role, m.content) for m in session.messages]`;
2. `add_message(user, content)`;
3. `tracker = TokenUsage(); profile = profile_store.prompt_profile()`;
4. `result = pipeline.run(query=content, history=history, top_k=5, usage=tracker, profile=profile)`;
5. `ai_text = response["text"]`; `event_ids` из `response["events"]` (нормализация строк/дублей);
6. `usage_payload = result.get("token_usage") or tracker.to_dict()` (при исключении пайплайна — `tracker.to_dict()`);
7. `add_message(assistant, ai_text, usage=usage_payload, event_ids=event_ids)`; ошибки пайплайна не роняют HTTP:
   ответ 200 с fallback-текстом «Получил ваш вопрос … (Ошибка при обработке — проверьте логи)».

### `DELETE /api/chats/{session_id}`

- `200` — `{"message": "Chat deleted"}`.
- `404` — `"Chat session not found"`.

### Мини-карточки в ответе чата

`message.events` — массив карточек, собираемых в `_chat_message_dict` из `EventStore` по `message.event_ids`:

| Поле карточки | Тип | Происхождение |
|---|---|---|
| `id` | string | event id |
| `title` | string | событие (`"Мероприятие недоступно"` если удалено) |
| `description` | string | `""` если удалено |
| `date_time` | string\|null | ISO `Event.date_time` / `null` |
| `location` | string | `""` если удалено |
| `hours` | int | `0` если удалено |
| `participation_limit` | int | `0` если удалено |
| `participation_count` | int | `0` если удалено |
| `tags` | string[] | `[]` если удалено |
| `deleted` | bool | `True` только для удалённого события |

Карточки не хранятся в JSON — пересобираются при каждом `GET`/`POST message` по текущему `EventStore`,
поэтому удаление события сразу превращает карточку в заглушку.

## Бенчмарк-лаборатория

Единый временной формат полей времени: ISO-8601 от `datetime.now()` (`started_at`/`finished_at`).
Состояние и результаты — **в памяти процесса** (`BenchmarkRunner` под `RLock`), не персистятся, не разделяются
между воркерами.

### `GET /api/benchmark/template`

`200` — JSON-массив примеров:

```json
[
  {"query": "Порекомендуй мне мероприятие для юристов", "expected_event_ids": []},
  {"query": "Порекомендуй мне что-нибудь кроме темы с пожилыми", "expected_event_ids": []}
]
```

Пустой `expected_event_ids` допустим; валидация удаляет пустые/дубли при загрузке. Готовый пример —
[`benchmark_example.json`](benchmark_example.json) (100 запросов по тестовому набору).

### `POST /api/benchmark` — загрузить бенчмарк

`multipart/form-data`, поле `file`. Схема:

```json
[
  {"query": "Порекомендуй мероприятие для юристов", "expected_event_ids": ["<id>", "<id>"]}
]
```

- `query` — непустая строка после `strip()` (иначе строка с `row`/`error` в 422);
- `expected_event_ids` — список строк; пустые/пробельные/duplicates удаляются.

Ответ `200`:

```json
{"loaded": true, "name": "bench.json", "total": 2, "cases": [{"query": "…", "expected_event_ids": ["…"]}]}
```

Ошибки (`422`, `detail` — строка либо объект для построчных ошибок):

- `"Invalid JSON: …"` / `"Failed to read file: …"`;
- `"Benchmark JSON must be an array of objects"` (не массив);
- `{"message": "Invalid benchmark rows", "errors": [{"row": 2, "error": "…"}]}` — невалидные строки (до 20 ошибок);
- `"Benchmark must contain at least one case"` — пустой массив/все строки невалидны.

Невалидный **сам файл** не трогает уже загруженный бенчмарк. Успешная загрузка сбрасывает состояние
прогона в `idle` (активный прогон блокирует перезагрузку — `409`).

### `GET /api/benchmark` — текущий датасет

`200` — `{"loaded": bool, "name": str|null, "total": int, "cases": [...]}`. Без загрузки — `loaded:false,total:0`.

### `POST /api/benchmark/run` — запуск прогона

Тело: `{"rag_type": "naive"}` (по умолчанию `"modular"` — `"naive"`/`"modular"`; неизвестный → `422`).

- `200` — snapshot с `status: "running"` (или `completed` если успел завершиться до ответа).
- `422` — нет загруженного бенчмарка / неизвестный `rag_type` (`"Unknown rag_type: …"`, `"Benchmark is not loaded"`).
- `409` — `{"detail": "Benchmark run is already in progress"}` (перезапуск при работающем потоке запрещён;
  повторный запуск после `completed/failed/idle` — разрешён).

Поток (daemon thread):

1. один раз резолвит профиль через `profile_provider` (`profile_store.prompt_profile` в `server.py`),
   `profile` → `pipeline.run(..., profile=profile)`;
2. на каждый кейс — свой `TokenUsage` (не смешивается с другими кейсами/чатами);
3. исключение кейса не роняет прогон: `row.error`, `response={"text":"ERROR: …","events":[]}`, токены сохраняются;
4. `results`/`completed`/`progress` обновляются под локом;
5. по завершении — `compute_metrics(results)` → `metrics`, `status:"completed"`;
6. исключение всего прогона → `status:"failed"`, `error`, частичные `metrics` если есть.

### `GET /api/benchmark/run` — статус/прогресс/результаты

`200` — объект состояния:

```json
{
  "status": "idle|running|completed|failed",
  "rag_type": "naive|null",
  "total": 100,
  "completed": 42,
  "progress": 0.42,
  "started_at": "2026-...T...",
  "finished_at": "2026-...T...|null",
  "error": null,
  "metrics": { "...metrics...": null },
  "results": [ { "row fields": "см. ниже" } ]
}
```

- `progress` — `0..1`, `round(completed/total, 4)`.
- `metrics` до завершения — `null`, после — `compute_metrics`.
- `results` — частичные во время прогона; после — полный список.

### `GET /api/benchmark/csv` — скачать отчёт CSV

Экспортирует текущие строки прогона из `BenchmarkRunner.run_snapshot()` (`results`) в CSV (`text/csv; charset=utf-8`),
с UTF-8 BOM и `Content-Disposition: attachment; filename="benchmark_report.csv"`.

Колонки:

```
rag_type,index,query,expected_event_ids,predicted_event_ids,relevant_event_ids,irrelevant_event_ids,
total_tokens,prompt_tokens,completion_tokens,embedding_tokens,llm_calls,embedding_calls,answer,error
```

- списки id соединяются через `|` (ответ/ошибка CSV-экранируются стандартным writer);
- ответ по умолчанию `409 {"detail": "No benchmark results to export"}`, пока `results` пуст (до первого прогона);
- `rag_type` берётся из снимка прогона (может быть `null` при `idle`/пустом — но в `409`-ветке не достигается).

Поле строки результата:

| Поле | Тип | Смысл |
|---|---|---|
| `index` | int | 1-based № кейса |
| `query` | string | запрос |
| `expected_event_ids` | string[] | валидный набор (после trim/dedup) |
| `predicted_event_ids` | string[] | из `response["events"]` + UUID в `response["text"]`, без дублей |
| `relevant_event_ids` | string[] | предсказанные id из `expected_event_ids` |
| `irrelevant_event_ids` | string[] | предсказанные id вне `expected_event_ids` |
| `answer` | string | `response["text"]` / `"ERROR: …"` |
| `tokens` | object | `prompt_tokens, completion_tokens, embedding_tokens, total_tokens, llm_calls, embedding_calls` |
| `error` | string\|null | текст исключения пайплайна |

Метрики (ключи `metrics`):

| Ключ | Формула / смысл |
|---|---|
| `micro_precision` | `total_relevant / total_predicted` (0.0 при пустых предсказаниях) |
| `total_relevant_ids`, `total_irrelevant_ids`, `total_predicted_ids` | суммы по строкам |
| `total_prompt_tokens`, `total_completion_tokens`, `total_embedding_tokens`, `total_tokens` | суммы `tokens.*` (prompt+completion+embedding) |
| `avg_tokens_per_query` | `total_tokens / queries_total` — на один пользовательский запрос, не на вызов LLM |
| `total_llm_calls`, `avg_llm_calls_per_query`, `total_embedding_calls` | число вызовов LLM/embeddings |
| `queries_total`, `queries_completed`, `queries_with_errors` | счётчики строк |

Пример `metrics` (mock-режим, без ключа):

```json
{
  "queries_total": 100,
  "queries_completed": 100,
  "queries_with_errors": 0,
  "total_predicted_ids": 0,
  "total_relevant_ids": 0,
  "total_irrelevant_ids": 0,
  "micro_precision": 0.0,
  "total_prompt_tokens": 0,
  "total_completion_tokens": 0,
  "total_embedding_tokens": 200,
  "total_tokens": 200,
  "avg_tokens_per_query": 2.0,
  "total_llm_calls": 0,
  "avg_llm_calls_per_query": 0.0,
  "total_embedding_calls": 100
}
```

## Коды ошибок

| Код | Когда |
|---|---|
| `200` | успех (включая fallback-ответ чата при исключении пайплайна — это не HTTP-ошибка) |
| `201` | событие создано/seed выполнен/сессия создана |
| `404` | событие/чат не найдены (`"Event not found"`, `"Chat session not found"`) |
| `409` | бенчмарк уже идёт (`POST /api/benchmark/run` при активном потоке; `POST /api/benchmark` при перезагрузке) |
| `422` | Pydantic-тело; `page/page_size` вне диапазона; пустой/невалидный тег; невалидный профиль;
 пустой `query` бенчмарка; `rag_type` неизвестен; бенчмарк не загружен; невалидный JSON/не массив/ошибки строк импорта/бенчмарка |
| `503` | `POST /api/search`, если `embedding_client.embed(...)` вернул `None` (нет ключа/SDK/сеть) |
| `500` | незахваченные исключения: сетевые ошибки Qdrant в `upsert/search/init_collection`, сбои пайплайна вне try,
  ошибки startup при недоступном Qdrant (lifespan) |

Формат `detail`:

- строка: `{"detail": "Event not found"}`;
- объект для построчных ошибок бенчмарка:
  `{"detail": {"message": "Invalid benchmark rows", "errors": [{"row": 2, "error": "…"}]}}`.

## Примеры (сводно)

Создать событие и найти его через RAG-чат:

```bash
curl -X POST http://localhost:8000/api/events \
  -H 'Content-Type: application/json' \
  -d '{"title":"Эко-субботник","description":"Уборка берега","hours":3,"tags":["tag_eco_1"]}'
# → 201 {"id":"94a9...","message":"Event created and vectorized"}

curl -X POST http://localhost:8000/api/rag-types
# → [{"id":"naive",...},{"id":"modular",...}]

curl -X POST http://localhost:8000/api/chats
# → 201 {"id":"<sid>","title":"Новый чат"}

curl -X POST http://localhost:8000/api/chats/<sid>/message \
  -H 'Content-Type: application/json' \
  -d '{"content":"Порекомендуй эко-мероприятие","rag_type":"modular"}'
# → 200 messages[1]: usage + event_ids + events[] (карточки), content — текст RAG
```

Прогнать бенчмарк:

```bash
curl http://localhost:8000/api/benchmark/template -o template.json          # пример и валидация формы
curl -F 'file=@benchmark_example.json' http://localhost:8000/api/benchmark  # 200 loaded=true
curl -X POST http://localhost:8000/api/benchmark/run -d '{"rag_type":"naive"}'
# → 200 {"status":"running", "total":100, "completed":0, "progress":0.0}
curl http://localhost:8000/api/benchmark/run                                # poll: status/metrics/results
```

Установить профиль (влияет на modular RAG и бенчмарк):

```bash
curl -X PUT http://localhost:8000/api/profile \
  -H 'Content-Type: application/json' \
  -d '{"interests":["tag_eco_1","tag_soc_1"],"about":"Люблю природу и помогать людям"}'
# → 200 {"interests":["tag_eco_1","tag_soc_1"],"about":"Люблю природу и помогать людям"}
```





- Формат: JSON UTF-8 (`application/json`), кроме `POST /api/import` и `POST /api/benchmark` — `multipart/form-data`
  (поле `file`), `GET /` — HTML, `GET /static/*` — статика.
- Ошибки FastAPI: `{"detail": "<string>" | object}`. Pydantic-ошибки — `422` со стандартной структурой
  `detail: [{loc, msg, type}]`.
- Даты: ISO-8601 строки (например `"2026-12-30T15:00:00"`), в JSON-схемах поле `date_time` может быть `null`.
- Идентификаторы событий: UUID4 строки (совпадают с id точки в Qdrant).
- Теги: только коды из `VALID_TAGS`: `tag_eco_1`, `tag_soc_1`, `tag_evn_1`, `tag_int_1`, `tag_don_1`.
- Пагинация событий: `page` (`>=1`, default `1`), `page_size` (`1..100`, default `10`).
- Аутентификации/rate limiting нет.
- Без `CLOUD_API_KEY` приложение стартует; LLM/embeddings — деградированный режим: классификатор mock (OOS),
  rewriter возвращает исходный запрос, generator fallback, embeddings `None`. В таком режиме `/api/search`
  отвечает `503`, чат работает без сети (fallback-текст), бенчмарк даёт `micro_precision == 0.0` без LLM-эмбеддингов
  у `naive` и модульного RAG.

Тела запросов/ответов ниже — фактические схемы из Pydantic/`dict`, без сокращений, где они определены кодом.
