"""LLM client protocol + a deterministic fake so no lane needs an API key to test."""
from __future__ import annotations

from typing import Protocol, TypeVar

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
