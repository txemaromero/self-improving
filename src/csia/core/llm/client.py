"""Unified async LLM client: cache → budget → concurrency/rate limit → retries → accounting.

Every csia module talks to LLMs only through this class.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
from collections import defaultdict
from collections.abc import Coroutine, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from csia.core.config.schema import CostConfig, LLMConfig
from csia.core.llm.backends.base import Backend, RetryableLLMError
from csia.core.llm.backends.mock import MockBackend
from csia.core.llm.budget import BudgetExceeded, BudgetGuard, CostEstimate, Price, PriceTable
from csia.core.llm.cache import ResponseCache, cache_key
from csia.core.llm.ratelimit import AsyncRateLimiter
from csia.core.llm.types import Completion, LLMRequest, Usage, estimate_tokens

log = logging.getLogger(__name__)

#: When set (the test suite sets it), constructing a non-mock backend is an error (tests never call real APIs).
FORBID_REAL_LLM_ENV = "CSIA_FORBID_REAL_LLM"
#: Price table shipped with the package (edit or override with ``cost.pricing_file``).
DEFAULT_PRICING = Path(__file__).with_name("pricing.yaml")

T = TypeVar("T")


class RealLLMForbidden(RuntimeError):
    pass


def build_backend(cfg: LLMConfig) -> Backend:
    if cfg.backend == "mock":
        return MockBackend(seed=cfg.mock_seed, failure_rate=cfg.mock_failure_rate)
    if os.environ.get(FORBID_REAL_LLM_ENV):
        raise RealLLMForbidden(
            f"backend {cfg.backend!r} requested while {FORBID_REAL_LLM_ENV} is set (tests never call real APIs)"
        )
    if cfg.backend == "anthropic":
        from csia.core.llm.backends.anthropic_backend import AnthropicBackend

        return AnthropicBackend(
            api_key_env=cfg.api_key_env,
            base_url=cfg.base_url,
            timeout_s=cfg.timeout_s,
            effort=cfg.effort,
            fallbacks=cfg.fallbacks,
        )
    from csia.core.llm.backends.openai_backend import OpenAIBackend

    return OpenAIBackend(
        compatible=cfg.backend == "openai_compatible",
        api_key_env=cfg.api_key_env,
        base_url=cfg.base_url,
        timeout_s=cfg.timeout_s,
        send_sampling_params=cfg.send_sampling_params,
    )


@dataclass
class UsageStats:
    requests: int = 0
    cache_hits: int = 0
    retries: int = 0
    failures: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    unpriced_requests: int = 0
    by_tag: dict[str, Usage] = field(default_factory=lambda: defaultdict(Usage))

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "retries": self.retries,
            "failures": self.failures,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "unpriced_requests": self.unpriced_requests,
            "by_tag": {k: [v.input_tokens, v.output_tokens] for k, v in self.by_tag.items()},
        }


class LLMClient:
    def __init__(
        self,
        config: LLMConfig,
        *,
        backend: Backend | None = None,
        cache: ResponseCache | None = None,
        budget: BudgetGuard | None = None,
        prices: PriceTable | None = None,
    ) -> None:
        self.config = config
        self.backend = backend if backend is not None else build_backend(config)
        self.cache = cache
        self.prices = prices or (budget.prices if budget else PriceTable())
        self.budget = budget
        self.stats = UsageStats()
        self._aborted: BudgetExceeded | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._limiter = AsyncRateLimiter(config.requests_per_minute, config.tokens_per_minute)

    def _bind_loop(self) -> None:
        """asyncio primitives belong to one event loop; recreate them if ``*_sync`` started a new one."""
        loop = asyncio.get_running_loop()
        if loop is not self._loop:
            self._loop = loop
            self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
            self._limiter = AsyncRateLimiter(self.config.requests_per_minute, self.config.tokens_per_minute)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, llm: LLMConfig, cost: CostConfig | None = None) -> LLMClient:
        cache = ResponseCache(Path(llm.cache_dir) / "llm_cache.sqlite") if llm.cache_dir else None
        pricing = cost.pricing_file if cost is not None and cost.pricing_file else DEFAULT_PRICING
        if not Path(pricing).exists():
            raise FileNotFoundError(f"pricing file not found: {pricing}")
        prices = PriceTable.from_yaml(pricing)
        if llm.backend == "mock":  # a simulated model never costs money, whatever its name
            prices.prices.setdefault(llm.model, Price(0.0, 0.0))
        budget = None
        if cost is not None and (cost.budget_usd is not None or cost.budget_tokens is not None):
            budget = BudgetGuard(prices, cost.budget_usd, cost.budget_tokens)
        return cls(llm, cache=cache, budget=budget, prices=prices)

    # ------------------------------------------------------------------ helpers
    def resolve(self, request: LLMRequest) -> LLMRequest:
        """Fill unset fields with the configured defaults."""
        return dataclasses.replace(
            request,
            model=request.model or self.config.model,
            max_tokens=request.max_tokens or self.config.max_tokens,
            temperature=self.config.temperature if request.temperature is None else request.temperature,
            top_p=self.config.top_p if request.top_p is None else request.top_p,
        )

    def estimate(
        self, requests: Iterable[LLMRequest], expected_output_tokens: int | None = None
    ) -> CostEstimate:
        """Upper-bound-ish estimate for ``--dry-run`` (output = max_tokens unless given)."""
        total = CostEstimate(usd=0.0)
        for req in requests:
            r = self.resolve(req)
            assert r.model is not None and r.max_tokens is not None
            out = expected_output_tokens if expected_output_tokens is not None else r.max_tokens
            total = total + CostEstimate.for_requests(
                r.model, 1, estimate_tokens(r.prompt_chars()), out, self.prices
            )
        return total

    # ------------------------------------------------------------------ core API
    async def complete(self, request: LLMRequest) -> Completion:
        self._bind_loop()
        req = self.resolve(request)
        assert req.model is not None and req.max_tokens is not None
        key = cache_key(req.cache_payload(self.backend.name))
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats.cache_hits += 1
                return Completion.from_json(hit, tag=req.tag)

        async with self._semaphore:
            if self._aborted is not None:
                raise BudgetExceeded(f"aborted after budget exhaustion: {self._aborted}")
            input_estimate = estimate_tokens(req.prompt_chars())
            reservation = None
            if self.budget is not None:
                try:
                    reservation = self.budget.reserve(req.model, input_estimate, req.max_tokens)
                except BudgetExceeded as exc:
                    self._aborted = exc
                    raise
            await self._limiter.acquire(input_estimate + req.max_tokens)
            try:
                response = await self._call_with_retries(req)
            except BaseException:
                self.stats.failures += 1
                if reservation is not None and self.budget is not None:
                    self.budget.release(reservation)
                raise

        cost = (
            self.budget.commit(reservation, response.model, response.usage)
            if reservation is not None and self.budget is not None
            else self.prices.cost(response.model, response.usage)
        )
        self.stats.requests += 1
        self.stats.usage = self.stats.usage + response.usage
        self.stats.by_tag[req.tag] = self.stats.by_tag[req.tag] + response.usage
        if cost is None:
            self.stats.unpriced_requests += 1
        else:
            self.stats.cost_usd += cost
        completion = Completion(
            text=response.text,
            model=response.model,
            usage=response.usage,
            finish_reason=response.finish_reason,
            cost_usd=cost,
            tag=req.tag,
        )
        if self.cache is not None:
            self.cache.put(key, completion.to_json())
        return completion

    async def _call_with_retries(self, req: LLMRequest) -> Any:
        attempt_no = 0
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(RetryableLLMError),
            stop=stop_after_attempt(self.config.max_retries + 1),
            wait=wait_exponential_jitter(
                multiplier=self.config.retry_initial_s,
                max=self.config.retry_max_s,
                jitter=self.config.retry_initial_s,
            ),
            reraise=True,
        ):
            with attempt:
                if attempt_no > 0:
                    self.stats.retries += 1
                attempt_no += 1
                return await self.backend.generate(req)
        raise AssertionError("unreachable")  # pragma: no cover

    async def batch(
        self,
        requests: Sequence[LLMRequest],
        *,
        on_budget_exceeded: Literal["raise", "partial"] = "raise",
    ) -> list[Completion | None]:
        """Run many requests concurrently (bounded by ``max_concurrency``), preserving order.

        On budget exhaustion no new request is dispatched; in-flight ones finish and are cached.
        With ``"partial"`` the missing results are ``None``; with ``"raise"`` a :class:`BudgetExceeded`
        carrying ``partial_results`` is raised.
        """
        self._bind_loop()
        results: list[Completion | None] = [None] * len(requests)
        budget_error: BudgetExceeded | None = None

        async def run(i: int, r: LLMRequest) -> None:
            nonlocal budget_error
            try:
                results[i] = await self.complete(r)
            except BudgetExceeded as exc:
                budget_error = budget_error or exc

        await asyncio.gather(*(run(i, r) for i, r in enumerate(requests)))
        if budget_error is not None:
            log.warning("LLM budget exhausted: %s", budget_error)
            if on_budget_exceeded == "raise":
                raise BudgetExceeded(str(budget_error), partial_results=results)
        return results

    # ------------------------------------------------------------------ sync conveniences
    def complete_sync(self, request: LLMRequest) -> Completion:
        return _run(self.complete(request))

    def batch_sync(
        self, requests: Sequence[LLMRequest], *, on_budget_exceeded: Literal["raise", "partial"] = "raise"
    ) -> list[Completion | None]:
        return _run(self.batch(requests, on_budget_exceeded=on_budget_exceeded))

    async def aclose(self) -> None:
        await self.backend.aclose()
        if self.cache is not None:
            self.cache.close()

    def summary(self) -> dict[str, Any]:
        out = self.stats.to_dict()
        if self.budget is not None:
            out["budget"] = self.budget.summary()
        return out


def _run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)
