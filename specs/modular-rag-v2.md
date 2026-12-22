# Modular RAG v2 — детальная архитектура пайплайна

> Статус: текущий default-механизм (`rag_type="modular_v2"`).
> Место: `rag_system/pipeline_v2.py`, `rag_system/hyde.py`; v1 остаётся `modular` в `rag_system/pipeline.py`.
> Вводная: `specs/architecture.md`, разрез классификатора: `specs/intent-classifier.md`.

## 1. Зачем v2

Две проблемы v1:

1. любой запрос шёл через **три LLM-вызова** (классификатор → rewrite → генератор), даже если достаточно
   эмбеддинга+LLM; дороже и больше ложных решений слабой модели;
2. размытые запросы без явного направления («посоветуй что-нибудь», «мне интересна юридическая тема»)
   получали эмбеддинг сырого запроса (часто слишком бедный) или rewrite профилем, который подменял тему.

v2 не ломает v1: `RagPipelineV2` — отдельный пайплайн с тем же контрактом
`BaseRagPipeline.run(query, history, top_k, usage, profile)`, регистрируется как `modular_v2`
(старый `modular` оставлен для сравнения) и используется по умолчанию в API/UI.

Ключевая идея:

> Классификатор/резолвер **не переписывают запрос и не вызывают LLM, пока это не оправдано**.
> Они детерминированно выбирают **стратегию retrieval**: `naive`, `hyde` или `query_rewrite`.
> LLM нужен только там, где он реально добавляет сигнал: переписывание «кроме/неявные предпочтения»
> + генерация ответа (плюс опциональный HyDE для размытых запросов).

## 2. Карта модулей

| Файл | Роль |
|---|---|
| `intent_classifier/features.py` | Правила: теги направлений, исключения, анафора, OOS, явная тема, статья, имплицитные предпочтения, `needs_llm_fallback`. Без LLM. |
| `intent_classifier/resolver.py` | `resolve_intent(features) -> CompositeUserIntent`: `target_entities`, `filters.tags`, `needs_query_rewrite/rewrite_reason`, **`retrieval_strategy`**. |
| `intent_classifier/classifier.py` | `GigaChatIntentClassifier.classify`: rules-first; LLM-fallback только для ambiguous и при клиенте; на любой ошибке/429 — rule-intent. Работает без ключа. |
| `intent_classifier/intent.py` | `CompositeUserIntent.retrieval_strategy: "naive"|"hyde"|"query_rewrite"`, валидаторы `rewrite_reason`, `filters.tags`. |
| `rag_system/intent_analyzer.py` | `analyze_intent`: нормализует стратегию; `needs_query_rewrite → query_rewrite`; неизвестная стратегия → `naive`. |
| `rag_system/hyde.py` | `HyDEGenerator.generate()` — гипотетический документ для эмбеддинга (LLM, `max_tokens=300`, токены в `TokenUsage`). |
| `rag_system/query_rewriter.py` | `QueryRewriter.rewrite()` — rewrite с профилем/исключениями (существующий). |
| `rag_system/retriever.py` | `Retriever.search(..., filters)`; `QdrantVectorStore` строит `MatchAny` по `filters.tags`, пустые фильтры пропускаются. |
| `rag_system/response_generator.py` | LLM-ответ/`events`/токены. |
| `rag_system/pipeline_v2.py` | `RagPipelineV2.run`: маршрут, ретриевал-объединение, фолбэки, генерация. |
| `rag_system/registry.py` | `RAG_TYPE_INFO` добавляет `{id:"modular_v2", title:"Modular RAG v2", ...}`; остаётся `naive`/`modular`. |
| `server.py` | `rag_pipelines["modular_v2"] = RagPipelineV2(...)`; дефолт чата и `BenchmarkRunRequest.rag_type`. |

### Зависимости

```mermaid
graph TD
    A["/api/chats/.../message (rag_type=modular_v2, default) / /api/benchmark/run"] --> B["RagPipelineV2.run"]
    B --> C["features.py extract_intent_features"] --> D["resolver.py resolve_intent"]
    D --> |only ambiguous| E["GigaChat fallback (flat JSON, max_tokens=800)"]
    E --> |failure| D
    D --> F["analyze_intent: retrieval_strategy"]
    F --> |query_rewrite| G["QueryRewriter.rewrite (profile/usage)"]
    F --> |hyde| H["HyDEGenerator.generate (profile/history/usage)"]
    F --> |naive| I["Retriever.search (filters)"]
    G --> I
    H --> |hyde_text + original query| I
    I --> J["_retrieve: filter-empty fallback? events retry? merge event_id->max score->top_k"]
    J --> K["ResponseGenerator.generate (query=generation_query)"]
    K --> L["result.json: strategy, intent, hyde_query, rewritten_query, retrieval_queries, search_results, response, token_usage"]
```

## 3. Контракт намерения и выбор стратегии

### 3.1 Признаки (`features.py`)

Детерминированные правила:

- `filters.tags` — пять направлений как стемы (см. таблицу в коде); для донорских «спортивный центр/офис»
  не добавляет лишний `tag_evn_1`, остаётся только `tag_don_1`.
- `has_exclusions`: `кроме|без|не хочу|не надо|не нужно|не подходит|не интересует|исключ*|за исключением|но не|а не`.
- `has_anaphora + has_history`: `эти|это|первое|а в|а что` → нужен rewrite.
- `explicit_topic`: теги или доменные слова запроса (юристы, финансы, животные, дети, фестиваль…).
  Явная тема **запрещает** rewrite/профилю подменять смысл.
- `oos_signal`: «напиши код/стих/текст», «переведи», «реши задачу» → `is_in_scope=false`.
- `article_signal`: «как оформить/правила/порядок» → `target_entities=["article"]` (база сейчас — события).
- `implicit_preferences_signal`: «что-нибудь», «что выбрать», «интересное», «по душе», «люблю/нравится».
- `needs_llm_fallback`: только когда не сработал ни один уверенный признак. Единственный путь к LLM-классификатору.

На `benchmark_example.json` после правок: 8 `naive`, 2 `hyde`, 15 `query_rewrite`, 0 fallback.

### 3.2 Правила резолвера

```
if has_exclusions:                    strategy = "query_rewrite"
elif has_anaphora and has_history:    strategy = "query_rewrite"
elif implicit_preferences and not explicit_topic: strategy = "query_rewrite"
else:                                strategy = "hyde" if not tags else "naive"
```

Нормализации `analyze_intent`: приоритет `needs_query_rewrite => query_rewrite`; некорректная стратегия → `naive`;
`article` target не идёт в HyDE. Ни тегов, ни причин переписывать → `hyde` (размытые запросы).

Flat-contract LLM: короткий промпт с `retrieval_strategy`, `max_tokens=800`; при ошибке/429 — rule intent.
Без `CLOUD_API_KEY` rules-first тоже работает.

## 4. Поток исполнения

### 4.1 Шаги (псевдокод `RagPipelineV2.run`)

```text
1. tracker = usage or TokenUsage()
2. classification = classifier.classify(query, history, usage=tracker)
3. analysis = analyze_intent(classification.intent)
4. strategy = analysis.retrieval_strategy or "naive"
5. if analysis.needs_query_rewrite: strategy = "query_rewrite"
   elif strategy not in {"naive","hyde","query_rewrite"}: strategy = "naive"
6. forwarded_query = query
   hyde_query = None
   retrieval_queries = [query]

   - query_rewrite (analysis.needs_query_rewrite):
       forwarded_query = rewriter.rewrite(
           query, analysis.rewrite_reason, format_dialogue_history(history),
           profile=profile, usage=tracker,
       )
       retrieval_queries = [forwarded_query]
     hyde:
       hyde_query = hyde_generator.generate(query, history=history, profile=profile, usage=tracker)
       if hyde_query is None:
           strategy = "naive"          # модель недоступна/сбой → честный fallback
           retrieval_queries = [query]
       else:
           retrieval_queries = [hyde_query, query]   # оба эмбеддинга
     naive:
       retrieval_queries = [query]

7. search_results = _retrieve(retrieval_queries, intent, analysis, top_k, tracker)
8. all_docs = [doc with doc["store"] = sr.store_name for sr in search_results]
9. generation_query = forwarded_query if strategy == "query_rewrite" else query
10. response = generator.generate(
        query=generation_query, retrieved_docs=all_docs,
        target_entities=intent.target_entities, action_types=intent.action_types, usage=tracker,
    )
11. return {rag_type:"modular_v2", retrieval_strategy, intent, analysis, rewritten_query,
            hyde_query, retrieval_queries, search_results, response, token_usage}
```

### 4.2 Ретриевал `_retrieve`

```text
targets = analysis.search_targets (["article"] etc.) или ["events"] для in-scope;
filters = {"tags": [...]} if analysis.filters.tags else None
merged: dict[store_name, dict[event_id, doc]]
for text in dedup(retrieval_queries):
    vector = embedding_client.embed(text, usage=tracker)
    if no vector: warn; continue
    results = search(vector, text, targets, top_k, filters)
    - если filters и пусто: repeat без filters
    - если пусто и "events" не в targets: repeat по ["events"] (с фильтром, затем без)
for sr in results: bucket per store by event_id (keep max score)
final per store: sort by score desc, top_k → SearchResult(store_name, docs, query)
```

Смысл:
- объединение уменьшает риск потери релевантных документов при переписывании/HyDE;
- фолбэки из v1 остаются: пустой фильтр не «съедает» результаты, `MockStore` (`articles/projects`) пуст →
  события спасают ответ.
- top_k применяется на объединённый сторе-раздел (после merge), т.е. при HyDE два запроса суммарно не раздувают
  контекст больше `top_k` на стор.

## 5. Промпты/токены и контракт ответа

### 5.1 HyDE

`HYDE_SYSTEM_PROMPT` — просит **1–3 предложения описания идеального волонтёрского мероприятия** (тематика,
для кого, задачи), без названий/дат/адресов/ID; только текст (парсер не нужен).
`HyDEGenerator.generate(query, history, profile, usage)`:
- без клиента → `None` (fallback на `naive`);
- `chat_completion(max_tokens=300, temperature=0.0)`, ошибки логируются → `None`;
- `TokenUsage.llm_calls/total_tokens...` пополняются;
- `profile_context` строит «- интересы: …» / «- о себе: …» (то же `_format_profile`, что у rewriter).

### 5.2 Запрос-редакция

Используется существующий `QueryRewriter`; стратегия `query_rewrite` вызывает его **только** для
`analysis.needs_query_rewrite` (исключения/анафора/имплицитные предпочтения без явной темы), с тем же
профилем, историей и правилами «сохранять тему, исключать запрещённое». Важное отличие от v1: больше не
вызывается для прямых запросов с тегами/явной темой.

### 5.3 Генерация

`ResponseGenerator` принимает `generation_query`:
- `query_rewrite` → переписанный запрос (как v1);
- `naive/hyde` → исходный запрос (HyDE участвует только в ретриевале, не в формулировке ответа).
Документы после `_retrieve`; LLM возвращает `text` + `events` — как v1.

### 5.4 Result-контракт

| Ключ | Когда |
|---|---|
| `rag_type` | `"modular_v2"` |
| `retrieval_strategy` | фактическое значение после падений (`naive|hyde|query_rewrite`) |
| `intent` | `CompositeUserIntent` (включает `retrieval_strategy`) |
| `analysis` | `needs_query_rewrite`, `rewrite_reason`, `search_targets`, `filters`, `retrieval_strategy`, `is_oos` |
| `rewritten_query` | переписанный запрос или исходный |
| `hyde_query` | текст HyDE либо `null` |
| `retrieval_queries` | фактически эмбеддированные запросы (1 для naive/query_rewrite, 2 для hyde) |
| `search_results` | после `_retrieve` (`store_name`, `documents` c `store`, `count`) |
| `response` | `text` + `events` от `ResponseGenerator` |
| `token_usage` | `tracker.to_dict()`: classifier-fallback (если был), HyDE, rewriter, embedding, generator |

## 7. Падения и 429

| Компонент | Падение | Поведение |
|---|---|---|
| Классификатор | нет ключа/ошибка | правила всегда работают; LLM-fallback только для ambiguous; при ошибке/429 — rule-intent, бенчмарк-строка не падает |
| `HyDEGenerator` | нет клиента/сбой | `None` → стратегия падает на `naive` + исходный запрос, токены не тратятся |
| `QueryRewriter` | нет клиента/сбой | возвращает исходный запрос; стратегия остаётся `query_rewrite` в трассировке |
| Эмбеддинг | нет ключа | `None` → `_retrieve` предупреждает, пустой `SearchResult`; generator fallback |
| Фильтр непустой | Qdrant вернул пусто | повтор без фильтра; если пусто и `events` не в targets — повтор по `events` (фильтр → без) |
| Результат пуст | нет событий | строки бенчмарка `predicted_event_ids=[];`; микро-точность 0.0 только по размеченным id |
| Фидбек | активный прогон | `409` при select/create/update; прогон не затрагивается |

## 8. Токены

| Стадия | Когда | Куда попадает |
|---|---|---|
| `classifier` (fallback) | только ambiguous | `token_usage.llm_calls/total_tokens` |
| `QueryRewriter.rewrite` | `strategy=="query_rewrite"` | `token_usage` |
| `HyDEGenerator.generate` | `strategy=="hyde"` и клиент доступен | `token_usage.llm_calls+=1` |
| Эмбеддинг | по каждому `retrieval_queries` | `embedding_tokens/calls` |
| `ResponseGenerator` | всегда | `token_usage` |

Честный учёт: у `hyde` на запрос `llm_calls≈2` (HyDE + генератор), у `naive` `1`, у `query_rewrite` `2`
(rewriter + генератор; у ambiguous +1 классификатор), всё попадает в `row.tokens` бенчмарка.

## 9. API/UI/сборка

- `server.py`: `rag_pipelines["modular_v2"] = RagPipelineV2(api_key=..., qdrant_url=..., event_store=store,
  embedding_client=..., vector_store=vector_db)`; дефолт `ChatMessageRequest.rag_type` и
  `BenchmarkRunRequest.rag_type` — `"modular_v2"`; `GET /api/rag-types` включает `modular_v2`.
- UI: предпочтение `modular_v2`, затем `modular`, затем первый в `/api/rag-types`.
- `benchmark_example.json`: 25 кейсов; (8 naive / 2 hyde / 15 query_rewrite), все про мероприятия.
- `specs/architecture.md` п.16 «Modular RAG v2»; дерево модулей включает `pipeline_v2.py`, `hyde.py`, `store.py`.

## 10. Тесты

| Тест | Что покрывает |
|---|---|
| `tests/test_intent_features.py` | 5 тегов, исключения, анафора+история, OOS, `article_signal`, `needs_llm_fallback`, `retrieval_strategy` routing |
| `tests/test_classifier.py` | rules-first без LLM для явных запросов, 429 → rule-intent, ambiguous → LLM-fallback |
| `tests/test_rag_v2.py` | naive: один эмбеддинг и теги; hyde: 2 эмбеддинга (hyde+original) и `hyde_query`; None → naive fallback; query_rewrite: рерайтер с reason и только переписанный запрос |
| `tests/test_benchmark.py` | `excluded_event_ids`/`unknown_event_ids` в build_row/CSV, метрики только по размеченным, ошибки завершённых строк, `BenchmarkStore`, like/dislike перемещают id |
| `tests/test_server_api.py` | `modular_v2` в `/api/rag-types`, chat default v2 (фейк эмбеддинг), CRUD/select/download/feedback активного бенчмарка, совместимость `/api/benchmark*` |

## 11. Точки расширения


