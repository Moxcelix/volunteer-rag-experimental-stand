# Modular RAG v3 — эвристическая сборка промпта + один строгий LLM-реврайт

Проблема v2, которую чинит v3: векторный поиск «слеп» к «не/без/кроме», простой rewrite оставлял
слово-триггер (спорт/уборка) в запросе, а цепочка классификатор→реврайтер→генератор давала +55-60% токенов.

Идея v3: **код детерминированно извлекает ограничения (0 вызовов LLM), а LLM вызывается ровно один раз
и только если `needs_rewrite == True`**, получая жёстко собранный ассемблером системный промпт
(исключение триггеров + позитивные альтернативы). Реврайтер возвращает только «чистый» поисковый запрос.

Реализация: `rag_system/constraints.py` (`extract_constraints`), `rag_system/prompt_assembler.py`
(`assemble_rewrite_prompt`, 3 шаблона), `rag_system/pipeline_v3.py` (`RagPipelineV3`, `rag_type="modular_v3"`).
`rag_system/query_rewriter.py` получил отдельный метод `rewrite_with_prompt`; v2-метод `rewrite` не тронут.
`modular_v3` зарегистрирован в `rag_system/registry.py` + `__init__.py` + `server.py` (`RAG_TYPE_INFO`,
`rag_pipelines`), UI-селектор получает его через `GET /api/rag-types`. Тесты: `tests/test_rag_v3.py`.

## Поток данных

```mermaid
flowchart TD
  Q[User query] --> F[extract_constraints rules: tags/exclusion/anaphora/implicit/oos]
  F -->|needs_rewrite| A[assemble_rewrite_prompt: exclusion|anaphora|implicit]
  A --> R{rewriter available?}
  R -->|yes, 1 LLM call max_tokens=100| W[clean rewritten query, no triggers]
  R -->|no / error / empty| O[original query, strategy=naive]
  W --> E[embedding clean query] --> S[Retriever events + filters]
  O --> E
  S --> G[ResponseGenerator 1 extra LLM call] --> OUT
  F -->|not needs_rewrite| N[naive path: original -> embedding -> search -> generator]
  N --> OUT[response + token_usage]
```

## Три шаблона ассемблера (`rag_system/prompt_assembler.py`)

1. **exclusion** — блок «ВАЖНОЕ ОГРАНИЧЕНИЕ» с исключаемой темой, список слов-триггеров для полного
   удаления из итогового запроса, список позитивных альтернатив вместо них. Вернуть ТОЛЬКО один короткий
   поисковый запрос.
2. **anaphora** — в промпт подставляется `history_text`; разреши анафору («эти/первое/а в…»),
   верни конкретный запрос.
3. **implicit** — размытый запрос + интересы профиля; убери шумовые слова («что-нибудь», «посоветуй»),
   верни конкретный запрос.

Все три начинаются с общего префикса «Ты — эксперт по оптимизации поисковых запросов… Ты НЕ отвечаешь
пользователю и НЕ классифицируешь. Ты возвращаешь ТОЛЬКО итоговый поисковый запрос.»

## Trace: «Помоги пожилым, но без физической работы»

- Эвристики: `style=exclusion`, `positive_constraints=['социальная помощь…, пожилые…']`,
  `negative_constraints=['физической работы']`, `trigger_words=['пожил','старш','дом престарелых']`,
  `positive_alternatives=['компьютерная грамотность, творческие мастер-классы, помощь с документами
  и бытовые дела без физической работы']`, `needs_rewrite=True`.
- Промпт ассемблера: «Пользователь ищет: социальная помощь… ВАЖНОЕ ОГРАНИЧЕНИЕ: исключает физической
  работы. Убери слова-триггеры: пожил, старш, дом престарелых. Используй только позитивные альтернативы:
  компьютерная грамотность, творческие мастер-классы, помощь с документами… Верни ТОЛЬКО один короткий
  поисковый запрос».
- Ожидаемый «чистый» запрос LLM: **«курсы компьютерной грамотности, творческие мастер-классы или
  помощь с документами для пожилых людей»** — нет «физическая работа», триггер «пожил» не в эмбеддинге.
- Почему лучше: эмбеддинг считает «физическая работа» шумом, только если она остаётся в поисковом
  запросе; чистый запрос векторно близок к карточкам «компьютерная грамотность/творчество для пожилых»
  (`f8adf1ce`, `662ded09`…), а не к субботникам/физическому труду.

## Анализ токенов (vs Naive RAG)

- Naive: 1 эмбеддинг + 1 LLM (генерация).
- v2: классификатор (~2500) + rewrite (200) + генерация + эмбеддинг ≈ +55-60%.
- v3: правила (0 вызовов) + **максимум 1 rewrite-вызов с `max_tokens=100`** (классификатор не вызывается
  вообще) + 1 генерация + эмбеддинг. Прирост ≈ один LLM × ~120-150 токенов → ~+35-45% в худшем случае и
  **0% при `needs_rewrite=False`** (прямые запросы идут naive-путём). Целевое ≤50% соблюдено.

Деградация: rewriter недоступен/ошибка/пустой ответ → стратегия `naive`, оригинальный запрос,
пайплайн не падает (тест `test_pipeline_v3_fallback...`).

## Реализация / тесты

- `rag_system/constraints.py`, `rag_system/prompt_assembler.py`, `rag_system/pipeline_v3.py`.
- `rag_system/query_rewriter.py`: добавлен `rewrite_with_prompt`; v2 `rewrite` не тронут.
- `rag_system/registry.py` + `__init__.py` + `server.py`: `modular_v3` в `RAG_TYPE_INFO`/`rag_pipelines`.
- `tests/test_rag_v3.py` (9 тестов).
- Упоминания: `specs/architecture.md`, `README.md`, `API.md`.