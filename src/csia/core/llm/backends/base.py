"""Backend interface: one provider call, no caching/retries/accounting (the client does those)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from csia.core.llm.types import BackendResponse, LLMRequest


class LLMError(RuntimeError):
    pass


class RetryableLLMError(LLMError):
    """Transient failure (rate limit, overload, 5xx, timeout): the client retries with backoff."""


class NonRetryableLLMError(LLMError):
    """Permanent failure (bad request, auth, unknown model): surfaced immediately."""


class Backend(ABC):
    name: str = "base"

    @abstractmethod
    async def generate(self, request: LLMRequest) -> BackendResponse:
        """``request`` arrives fully resolved: model, max_tokens and sampling defaults are filled in."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""


def apply_stop(text: str, stop: tuple[str, ...]) -> tuple[str, bool]:
    """Truncate ``text`` at the earliest stop sequence. Returns (text, stopped)."""
    cut = len(text)
    for s in stop:
        if s:
            idx = text.find(s)
            if idx != -1:
                cut = min(cut, idx)
    return text[:cut], cut < len(text)
