"""Real LLM clients with the SDKs mocked, so no API key or network is needed."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from pydantic import BaseModel

from app import llm
from app.generator import Generator, LLMAnswer
from app.llm import (
    AnthropicClient,
    FakeLLM,
    LLMConfigError,
    OpenAIClient,
    get_client,
)

FAKE_KEY = "sk-test-not-a-real-key"


class Pick(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def patched_instructor(monkeypatch):
    """Replace instructor's patchers with mocks and return them."""
    inst = MagicMock(name="instructor_client")
    monkeypatch.setattr("instructor.from_openai", MagicMock(return_value=inst))
    monkeypatch.setattr("instructor.from_anthropic", MagicMock(return_value=inst), raising=False)
    return inst


# ---------- OpenAIClient ----------
def test_openai_reads_key_and_model_from_env(monkeypatch, patched_instructor):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_MODEL", "gpt-test")
    ctor = MagicMock(name="OpenAI")
    monkeypatch.setattr(openai, "OpenAI", ctor)

    c = OpenAIClient()

    assert c.model == "gpt-test"
    assert ctor.call_args.kwargs["api_key"] == FAKE_KEY


def test_openai_missing_key_names_variable_only(monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", MagicMock())
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY is not set"):
        OpenAIClient()


def test_openai_repr_and_errors_never_show_key(monkeypatch, patched_instructor):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setattr(openai, "OpenAI", MagicMock())
    c = OpenAIClient(model="m")
    assert FAKE_KEY not in repr(c) and FAKE_KEY not in str(c)


def test_openai_complete_sends_system_and_user(patched_instructor):
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))])
    c = OpenAIClient(model="m", client=sdk)

    assert c.complete("sys", "usr") == "hello"
    kw = sdk.chat.completions.create.call_args.kwargs
    assert kw["model"] == "m"
    assert kw["temperature"] == 0.0
    assert kw["messages"] == [{"role": "system", "content": "sys"},
                              {"role": "user", "content": "usr"}]


def test_openai_complete_none_content_is_empty_string(patched_instructor):
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
    assert OpenAIClient(model="m", client=sdk).complete("s", "u") == ""


def test_openai_structured_uses_instructor(patched_instructor):
    patched_instructor.chat.completions.create.return_value = Pick(answer="x")
    c = OpenAIClient(model="m", client=MagicMock(), max_retries=3)

    out = c.structured("sys", "usr", Pick)

    assert out == Pick(answer="x")
    kw = patched_instructor.chat.completions.create.call_args.kwargs
    assert kw["response_model"] is Pick
    assert kw["max_retries"] == 3
    assert kw["model"] == "m"
    assert kw["messages"][0] == {"role": "system", "content": "sys"}


def test_openai_structured_through_real_sdk_and_instructor():
    """No mocks of our code or instructor: only the HTTP transport is faked."""
    seen: list[dict] = []
    answer = {"kind": "sql", "sql": "SELECT COUNT(*) FROM customers", "explanation": "count"}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"auth": request.headers.get("authorization"),
                     "body": json.loads(request.content)})
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "t1", "type": "function", "function": {
                    "name": "LLMAnswer", "arguments": json.dumps(answer)}}]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    sdk = openai.OpenAI(api_key=FAKE_KEY, base_url="http://test.invalid/v1",
                        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = OpenAIClient(model="m", client=sdk).structured("sys", "usr", LLMAnswer)

    assert isinstance(out, LLMAnswer)
    assert out.sql == "SELECT COUNT(*) FROM customers"
    assert seen[0]["body"]["model"] == "m"
    assert seen[0]["body"]["messages"][0]["content"] == "sys"


def test_openai_client_drives_generator(patched_instructor):
    from app.schema import Column, Schema, Table
    schema = Schema(tables=[Table(name="customers", columns=[
        Column(name="customer_id", type="INTEGER")])])
    patched_instructor.chat.completions.create.return_value = LLMAnswer(
        kind="sql", sql="SELECT COUNT(*) AS n FROM customers")

    out = Generator(OpenAIClient(model="m", client=MagicMock()), schema).generate("how many?")

    assert out.sql == "SELECT COUNT(*) AS n FROM customers"
    assert out.tables == ["customers"]


# ---------- AnthropicClient ----------
def test_anthropic_complete_and_structured(patched_instructor):
    sdk = MagicMock()
    sdk.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hi "), SimpleNamespace(type="text", text="there")])
    patched_instructor.messages.create.return_value = Pick(answer="y")
    c = AnthropicClient(model="claude-x", client=sdk)

    assert c.complete("sys", "usr") == "hi there"
    kw = sdk.messages.create.call_args.kwargs
    assert kw["system"] == "sys" and kw["messages"] == [{"role": "user", "content": "usr"}]
    assert kw["model"] == "claude-x" and kw["max_tokens"] > 0

    assert c.structured("sys", "usr", Pick) == Pick(answer="y")
    assert patched_instructor.messages.create.call_args.kwargs["response_model"] is Pick


def test_anthropic_without_sdk_or_key_fails_clearly(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_anthropic(name, *a, **kw):
        if name == "anthropic":
            raise ImportError("no anthropic")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_anthropic)
    with pytest.raises(LLMConfigError, match="anthropic"):
        AnthropicClient()


# ---------- get_client ----------
def test_get_client_follows_llm_provider(monkeypatch, patched_instructor):
    monkeypatch.setattr(openai, "OpenAI", MagicMock())
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_PROVIDER", "OpenAI ")
    assert isinstance(get_client(), OpenAIClient)

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert isinstance(get_client(client=MagicMock()), AnthropicClient)


def test_get_client_defaults_to_openai(monkeypatch, patched_instructor):
    assert isinstance(get_client(client=MagicMock()), OpenAIClient)


def test_get_client_explicit_provider_wins(monkeypatch, patched_instructor):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert isinstance(get_client("anthropic", client=MagicMock()), AnthropicClient)


def test_get_client_unknown_provider():
    with pytest.raises(LLMConfigError, match="unknown LLM_PROVIDER 'gemini'"):
        get_client("gemini")


def test_real_clients_satisfy_protocol():
    for cls in (*llm.PROVIDERS.values(), FakeLLM):
        assert callable(cls.complete) and callable(cls.structured)
