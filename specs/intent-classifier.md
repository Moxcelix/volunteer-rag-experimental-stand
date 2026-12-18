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
├── classifier.py      # GigaChatIntentClassifier — обёртка над GigaChat API
└── cli.py             # CLI-интерфейс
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
    model_name="GigaChat",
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
| `GIGACHAT_TOKEN` | Access-токен для GigaChat API | Да (для реальных запросов) |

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
- [x] GigaChatIntentClassifier (обёртка над API)
- [x] Mock-режим без credentials
- [x] CLI-интерфейс (single + batch)
- [x] Пакетные тесты
- [x] Dockerfile
- [x] Документация

## Следующие шаги

1. Интеграция с основным RAG-конвейером
2. Поддержка кастомных промптов через конфиг
3. Кэширование результатов классификации
4. A/B-бенчмарк точности классификатора
