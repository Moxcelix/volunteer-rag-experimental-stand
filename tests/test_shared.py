"""Tests for the shared helpers (text utils, LLM client, JSON store)."""

from shared.llm_client import build_cloud_client, chat_completion
from shared.text_utils import format_dialogue_history, strip_code_fences


class _FakeMessage:
    content = "ответ модели"


class _FakeChoice:
    message = _FakeMessage()


class _FakeResponse:
    choices = [_FakeChoice()]


class _FakeCompletions:
    def __init__(self) -> None:
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return _FakeResponse()


class _FakeClient:
    def __init__(self) -> None:
        self.chat = type("Chat", (), {"completions": _FakeCompletions()})()


def test_strip_code_fences():
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'


def test_strip_code_fences_without_fences():
    assert strip_code_fences('  {"a": 1}  ') == '{"a": 1}'


def test_format_dialogue_history():
    history = [("user", "привет"), ("assistant", "здравствуйте")]
    assert format_dialogue_history(history) == "user: привет\nassistant: здравствуйте"


def test_build_cloud_client_without_key(monkeypatch):
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    assert build_cloud_client(component="Test") is None


def test_chat_completion_passes_prompt_and_returns_text():
    client = _FakeClient()

    text = chat_completion(
        client,
        system_prompt="sys",
        user_prompt="usr",
        model="test-model",
        temperature=0.2,
        max_tokens=10,
    )

    assert text == "ответ модели"
    kwargs = client.chat.completions.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_tokens"] == 10
    assert kwargs["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]


def test_chat_completion_returns_empty_string_without_choices():
    class EmptyClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    return type("Resp", (), {"choices": []})()

    assert chat_completion(EmptyClient(), system_prompt="s", user_prompt="u") == ""
