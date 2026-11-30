"""Deterministic simulated LLM for tests and ``smoke`` runs.

Modules register *responders*: a predicate over the request plus a function that produces text from
the request and a seeded RNG. The first matching responder (highest priority first) answers.
The output depends only on (request, seed), so runs are reproducible and cacheable.
Fault injection (``failure_rate``) raises retryable errors deterministically per (request, attempt).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from csia.core.llm.backends.base import Backend, RetryableLLMError, apply_stop
from csia.core.llm.cache import cache_key
from csia.core.llm.types import CHARS_PER_TOKEN, BackendResponse, LLMRequest, Usage, estimate_tokens
from csia.core.repro import derive_seed

RespondFn = Callable[[LLMRequest, random.Random], str]
MatchFn = Callable[[LLMRequest], bool]


@dataclass(frozen=True)
class MockResponder:
    name: str
    matches: MatchFn
    respond: RespondFn
    priority: int = 0


def regex_responder(
    name: str,
    pattern: str,
    respond: RespondFn,
    *,
    where: str = "any",
    priority: int = 0,
    flags: int = re.DOTALL,
) -> MockResponder:
    """Match ``pattern`` against the system prompt, the last user message, or both (``where``)."""
    rx = re.compile(pattern, flags)

    def _matches(req: LLMRequest) -> bool:
        texts: list[str] = []
        if where in ("system", "any") and req.system:
            texts.append(req.system)
        if where in ("user", "any"):
            texts.append(req.last_user_text)
        return any(rx.search(t) for t in texts)

    return MockResponder(name, _matches, respond, priority)


class MockRegistry:
    def __init__(self) -> None:
        self._responders: dict[str, MockResponder] = {}

    def register(self, responder: MockResponder) -> None:
        self._responders[responder.name] = responder  # re-registering replaces (idempotent imports)

    def unregister(self, name: str) -> None:
        self._responders.pop(name, None)

    def match(self, request: LLMRequest) -> MockResponder | None:
        for r in sorted(self._responders.values(), key=lambda r: -r.priority):
            if r.matches(request):
                return r
        return None

    def names(self) -> list[str]:
        return sorted(self._responders)


#: Global registry; csia modules register their responders here at import time.
DEFAULT_REGISTRY = MockRegistry()

_WORDS = [
    "the",
    "model",
    "learns",
    "entity",
    "relation",
    "corpus",
    "knowledge",
    "article",
    "graph",
    "synthetic",
    "token",
    "data",
    "training",
    "evaluation",
    "reasoning",
    "answer",
    "question",
    "summary",
    "document",
    "pretraining",
    "context",
    "idea",
    "experiment",
]


def _default_respond(req: LLMRequest, rng: random.Random) -> str:
    n = rng.randint(12, 40)
    return " ".join(rng.choice(_WORDS) for _ in range(n)) + "."


DEFAULT_RESPONDER = MockResponder("default", lambda _r: True, _default_respond, priority=-(10**9))


class MockBackend(Backend):
    name = "mock"

    def __init__(
        self,
        registry: MockRegistry | None = None,
        *,
        seed: int = 0,
        failure_rate: float = 0.0,
    ) -> None:
        self.registry = registry if registry is not None else DEFAULT_REGISTRY
        self.seed = seed
        self.failure_rate = failure_rate
        self.calls = 0
        self.calls_by_responder: Counter[str] = Counter()
        self._attempts: Counter[str] = Counter()

    async def generate(self, request: LLMRequest) -> BackendResponse:
        key = cache_key(request.cache_payload(self.name))
        attempt = self._attempts[key]
        self._attempts[key] += 1
        self.calls += 1
        if self.failure_rate > 0:
            fail_rng = random.Random(derive_seed(self.seed, "mock-failure", key, attempt))
            if fail_rng.random() < self.failure_rate:
                raise RetryableLLMError(f"mock transient failure (attempt {attempt})")
        responder = self.registry.match(request) or DEFAULT_RESPONDER
        self.calls_by_responder[responder.name] += 1
        rng = random.Random(derive_seed(self.seed, "mock", key))
        text = responder.respond(request, rng)
        text, stopped = apply_stop(text, request.stop)
        finish = "stop_sequence" if stopped else "end_turn"
        max_chars = int((request.max_tokens or 1024) * CHARS_PER_TOKEN)
        if len(text) > max_chars:
            text, finish = text[:max_chars], "max_tokens"
        usage = Usage(estimate_tokens(request.prompt_chars()), estimate_tokens(text))
        return BackendResponse(text=text, usage=usage, finish_reason=finish, model=request.model or "mock")
