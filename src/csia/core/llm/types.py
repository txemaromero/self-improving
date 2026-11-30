"""Provider-neutral request/response types for :class:`csia.core.llm.LLMClient`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class LLMRequest:
    """One completion request. ``None`` fields take the client's configured defaults.

    ``sample_index`` distinguishes repeated samples of the same prompt (e.g. the 64 samples per
    QuALITY question) so that each one gets its own cache entry.
    ``tag`` is a free-form label used only for accounting (e.g. ``"entigraph/relations"``).
    """

    messages: tuple[Message, ...]
    system: str | None = None
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    seed: int | None = None
    sample_index: int = 0
    tag: str = ""

    @classmethod
    def from_prompt(cls, prompt: str, system: str | None = None, **kwargs: Any) -> LLMRequest:
        return cls(messages=(Message("user", prompt),), system=system, **kwargs)

    @property
    def last_user_text(self) -> str:
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg.content
        return ""

    def cache_payload(self, backend: str) -> dict[str, Any]:
        """Everything that determines the response; ``tag`` is deliberately excluded."""
        return {
            "backend": backend,
            "model": self.model,
            "system": self.system,
            "messages": [[m.role, m.content] for m in self.messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stop": list(self.stop),
            "seed": self.seed,
            "sample_index": self.sample_index,
        }

    def prompt_chars(self) -> int:
        return len(self.system or "") + sum(len(m.content) for m in self.messages)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens)


@dataclass(frozen=True)
class BackendResponse:
    """What a backend returns; the client turns it into a :class:`Completion`."""

    text: str
    usage: Usage
    finish_reason: str
    model: str  # the model that actually served the request (may differ under fallbacks)


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    usage: Usage
    finish_reason: str
    cached: bool = False
    cost_usd: float | None = None
    tag: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "usage": [self.usage.input_tokens, self.usage.output_tokens],
            "finish_reason": self.finish_reason,
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any], *, tag: str = "") -> Completion:
        inp, out = data["usage"]
        return cls(
            text=data["text"],
            model=data["model"],
            usage=Usage(int(inp), int(out)),
            finish_reason=data["finish_reason"],
            cached=True,
            cost_usd=data.get("cost_usd"),
            tag=tag,
        )


CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str | int) -> int:
    """Cheap provider-independent token estimate (~4 characters per token)."""
    n = text if isinstance(text, int) else len(text)
    return max(1, math.ceil(n / CHARS_PER_TOKEN))
