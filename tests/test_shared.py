"""Tests for the shared helpers (text utils, LLM client, JSON store)."""

from shared.llm_client import TokenUsage, build_cloud_client, chat_completion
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


def test_chat_completion_collects_token_usage():
    class Usage:
        prompt_tokens = 10
        completion_tokens = 5
        total_tokens = 15

    class Response:
        choices = [_FakeChoice()]
        usage = Usage()

    class Completions:
        @staticmethod
        def create(**kwargs):
            return Response()

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

    tracker = TokenUsage()
    text = chat_completion(Client(), system_prompt="s", user_prompt="u", usage=tracker)

    assert text == "ответ модели"
    assert tracker.llm_calls == 1
    assert tracker.prompt_tokens == 10
    assert tracker.completion_tokens == 5
    assert tracker.total_tokens == 15
    assert tracker.to_dict()["total_tokens"] == 15


def test_token_usage_supports_dict_usage_and_embedding():
    tracker = TokenUsage()
    tracker.add_chat_response({"usage": {"input_tokens": 7, "output_tokens": 3}})
    tracker.add_embedding_response({"usage": {"total_tokens": 4}})

    assert tracker.prompt_tokens == 7
    assert tracker.completion_tokens == 3
    assert tracker.embedding_tokens == 4
    assert tracker.total_tokens == 14
    assert tracker.to_dict() == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "embedding_tokens": 4,
        "total_tokens": 14,
        "llm_calls": 0,
        "embedding_calls": 0,
    }
