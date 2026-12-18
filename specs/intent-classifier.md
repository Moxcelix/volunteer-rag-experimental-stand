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
| `GIGACHAT_TOKEN` | API-key с platform.cloud.ru (для OpenAI-совместимого API) | Да (для реальных запросов) |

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
