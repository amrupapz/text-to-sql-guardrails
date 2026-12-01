"""Real LLM clients with token metering and a fixed seed, for the M9 eval.

The app's ``OpenAIClient`` / ``AnthropicClient`` take a ready SDK client. We hand them one
whose ``create`` method is wrapped to (a) record the token usage of every call, including
instructor's validation retries, and (b) pass a fixed ``seed`` (OpenAI only). Prompts,
temperature handling and the ``LLMClient`` protocol are untouched; temperature is set to 0.

Prices are USD per million tokens and are list prices at the time of writing; pass
``--price-in/--price-cached/--price-out`` to ``run_eval`` to override them. An unknown
model reports tokens only.
"""
from __future__ import annotations

import os
import threading
from dataclasses import asdict, dataclass
from typing import Any

from app.llm import AnthropicClient, LLMClient, OpenAIClient, _require_key

TEMPERATURE = 0.0
DEFAULT_SEED = 1234

#: model -> (input, cached input, output), USD per 1M tokens.
PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-2024-08-06": (2.50, 1.25, 10.00),
    "gpt-4o-2024-11-20": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0          # all prompt tokens, cached ones included
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def __sub__(self, other: Usage) -> Usage:
        return Usage(*(a - b for a, b in zip(asdict(self).values(), asdict(other).values())))

    def __add__(self, other: Usage) -> Usage:
        return Usage(*(a + b for a, b in zip(asdict(self).values(), asdict(other).values())))

    def cost(self, prices: tuple[float, float, float] | None) -> float | None:
        if prices is None:
            return None
        p_in, p_cached, p_out = prices
        uncached = self.input_tokens - self.cached_input_tokens
        return (uncached * p_in + self.cached_input_tokens * p_cached
                + self.output_tokens * p_out) / 1_000_000

    def as_dict(self, prices: tuple[float, float, float] | None) -> dict[str, Any]:
        c = self.cost(prices)
        return {**asdict(self), "cost_usd": None if c is None else round(c, 4)}


class Meter:
    """Thread-safe running total of token usage, plus failed calls."""

    def __init__(self) -> None:
        self._usage = Usage()
        self._lock = threading.Lock()
        self.failures: list[str] = []   # "ExceptionType: message" of each failed API call

    def fail(self, e: BaseException) -> None:
        with self._lock:
            self.failures.append(f"{type(e).__name__}: {str(e)[:300]}")

    def snapshot(self) -> Usage:
        with self._lock:
            return Usage(**asdict(self._usage))

    def add(self, input_tokens: int, cached: int, output_tokens: int) -> None:
        with self._lock:
            self._usage.calls += 1
            self._usage.input_tokens += input_tokens
            self._usage.cached_input_tokens += cached
            self._usage.output_tokens += output_tokens


def _int(v: Any) -> int:
    return int(v) if isinstance(v, (int, float)) else 0


def _record_openai(meter: Meter, resp: Any) -> None:
    u = getattr(resp, "usage", None)
    details = getattr(u, "prompt_tokens_details", None)
    meter.add(_int(getattr(u, "prompt_tokens", 0)), _int(getattr(details, "cached_tokens", 0)),
              _int(getattr(u, "completion_tokens", 0)))


def _record_anthropic(meter: Meter, resp: Any) -> None:
    u = getattr(resp, "usage", None)
    cached = _int(getattr(u, "cache_read_input_tokens", 0))
    created = _int(getattr(u, "cache_creation_input_tokens", 0))
    meter.add(_int(getattr(u, "input_tokens", 0)) + cached + created, cached,
              _int(getattr(u, "output_tokens", 0)))


def metered_client(meter: Meter, provider: str | None = None, model: str | None = None, *,
                   seed: int = DEFAULT_SEED, timeout_s: float = 60.0) -> LLMClient:
    """``LLMClient`` for ``provider``/``model`` (default: ``LLM_PROVIDER``/``LLM_MODEL``)."""
    name = (provider or os.environ.get("LLM_PROVIDER", "") or "openai").strip().lower()
    if name == "openai":
        import openai

        raw = openai.OpenAI(api_key=_require_key("OPENAI_API_KEY", None), timeout=timeout_s)
        completions = raw.chat.completions
        original = completions.create

        def create(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("seed", seed)
            try:
                resp = original(*args, **kwargs)
            except Exception as e:
                meter.fail(e)
                raise
            _record_openai(meter, resp)
            return resp

        completions.create = create  # instructor captures this bound method
        return OpenAIClient(model, client=raw, temperature=TEMPERATURE)
    if name == "anthropic":
        import anthropic

        raw = anthropic.Anthropic(api_key=_require_key("ANTHROPIC_API_KEY", None),
                                  timeout=timeout_s)
        messages = raw.messages
        original = messages.create

        def create_a(*args: Any, **kwargs: Any) -> Any:
            try:
                resp = original(*args, **kwargs)
            except Exception as e:
                meter.fail(e)
                raise
            _record_anthropic(meter, resp)
            return resp

        messages.create = create_a
        return AnthropicClient(model, client=raw, temperature=TEMPERATURE)
    raise ValueError(f"unknown provider {name!r}")


def prices_for(model: str, override: tuple[float | None, float | None, float | None]
               ) -> tuple[float, float, float] | None:
    base = PRICES_PER_MTOK.get(model)
    p_in, p_cached, p_out = override
    if p_in is None and p_out is None:
        return base
    if p_in is None or p_out is None:
        if base is None:
            return None
        p_in = base[0] if p_in is None else p_in
        p_out = base[2] if p_out is None else p_out
    return (p_in, p_in if p_cached is None else p_cached, p_out)
