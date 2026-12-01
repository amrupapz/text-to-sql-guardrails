"""LLM client protocol, a deterministic fake for tests, and the real provider clients.

    llm = get_client()   # LLM_PROVIDER=openai|anthropic, key + LLM_MODEL from the environment
"""
from __future__ import annotations

import os
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str:
        """Free-text completion."""
        ...

    def structured(self, system: str, user: str, response_model: type[T]) -> T:
        """Completion parsed into a Pydantic model (real impl: instructor)."""
        ...


class FakeLLM:
    """Test double. Queue canned outputs; calls are recorded for assertions.

    fake = FakeLLM()
    fake.queue_text("SELECT 1")
    fake.queue_model(GeneratedSQL(sql="SELECT 1"))
    """

    def __init__(self) -> None:
        self._texts: list[str] = []
        self._models: list[BaseModel] = []
        self.calls: list[dict] = []

    def queue_text(self, *texts: str) -> FakeLLM:
        self._texts.extend(texts)
        return self

    def queue_model(self, *models: BaseModel) -> FakeLLM:
        self._models.extend(models)
        return self

    def complete(self, system: str, user: str) -> str:
        self.calls.append({"kind": "text", "system": system, "user": user})
        if not self._texts:
            raise RuntimeError("FakeLLM: no queued text response")
        return self._texts.pop(0)

    def structured(self, system: str, user: str, response_model: type[T]) -> T:
        self.calls.append({"kind": "structured", "system": system, "user": user,
                           "model": response_model.__name__})
        if not self._models:
            raise RuntimeError("FakeLLM: no queued model response")
        out = self._models.pop(0)
        if not isinstance(out, response_model):
            raise TypeError(f"FakeLLM: queued {type(out).__name__}, wanted {response_model.__name__}")
        return out


# ---------- real clients ----------
DEFAULT_OPENAI_MODEL = "gpt-4o"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_TOKENS = 2048


class LLMConfigError(RuntimeError):
    """Provider, key or model configuration is missing or invalid."""


def _require_key(env_var: str, api_key: str | None) -> str:
    key = api_key or os.environ.get(env_var, "").strip()
    if not key:
        # Name the variable only. Never echo a key value.
        raise LLMConfigError(f"{env_var} is not set; add it to .env (see .env.example)")
    return key


class OpenAIClient:
    """``LLMClient`` backed by the OpenAI SDK, with instructor for ``structured``.

    The key comes from ``OPENAI_API_KEY`` and the model from ``LLM_MODEL`` unless
    passed in. ``client`` takes a ready ``openai.OpenAI`` (tests pass a mock).
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
        timeout_s: float = 60.0,
    ) -> None:
        import instructor
        import openai

        self.model = model or os.environ.get("LLM_MODEL", "").strip() or DEFAULT_OPENAI_MODEL
        self.temperature = temperature
        self.max_retries = max_retries
        if client is None:
            client = openai.OpenAI(api_key=_require_key("OPENAI_API_KEY", api_key),
                                   timeout=timeout_s)
        self._client = client
        self._instructor = instructor.from_openai(client)

    def __repr__(self) -> str:  # never include the key
        return f"OpenAIClient(model={self.model!r})"

    @staticmethod
    def _messages(system: str, user: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            messages=self._messages(system, user))
        return resp.choices[0].message.content or ""

    def structured(self, system: str, user: str, response_model: type[T]) -> T:
        return self._instructor.chat.completions.create(
            model=self.model, temperature=self.temperature, response_model=response_model,
            max_retries=self.max_retries, messages=self._messages(system, user))


class AnthropicClient:
    """``LLMClient`` backed by the Anthropic SDK (optional extra: ``pip install .[anthropic]``)."""

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_retries: int = 2,
        timeout_s: float = 60.0,
    ) -> None:
        import instructor

        self.model = model or os.environ.get("LLM_MODEL", "").strip() or DEFAULT_ANTHROPIC_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise LLMConfigError(
                    "LLM_PROVIDER=anthropic needs the anthropic package: "
                    "pip install -e '.[anthropic]'") from e
            client = anthropic.Anthropic(api_key=_require_key("ANTHROPIC_API_KEY", api_key),
                                         timeout=timeout_s)
        from_anthropic = getattr(instructor, "from_anthropic", None)
        if from_anthropic is None:  # instructor only exports it when anthropic is installed
            raise LLMConfigError("instructor's Anthropic support needs the anthropic package: "
                                 "pip install -e '.[anthropic]'")
        self._client = client
        self._instructor = from_anthropic(client)

    def __repr__(self) -> str:
        return f"AnthropicClient(model={self.model!r})"

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
            system=system, messages=[{"role": "user", "content": user}])
        return "".join(getattr(b, "text", "") for b in resp.content)

    def structured(self, system: str, user: str, response_model: type[T]) -> T:
        return self._instructor.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
            response_model=response_model, max_retries=self.max_retries,
            system=system, messages=[{"role": "user", "content": user}])


PROVIDERS: dict[str, type] = {"openai": OpenAIClient, "anthropic": AnthropicClient}


def get_client(provider: str | None = None, **kwargs: Any) -> LLMClient:
    """Build the client named by ``provider`` or ``LLM_PROVIDER`` (default: openai).

    Extra keyword arguments (``model``, ``api_key``, ...) go to the client.
    """
    name = (provider or os.environ.get("LLM_PROVIDER", "") or "openai").strip().lower()
    try:
        cls = PROVIDERS[name]
    except KeyError:
        raise LLMConfigError(
            f"unknown LLM_PROVIDER {name!r}; expected one of {sorted(PROVIDERS)}") from None
    return cls(**kwargs)
