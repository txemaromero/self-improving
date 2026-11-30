import asyncio
from pathlib import Path

import pytest

from csia.core.config import CostConfig, LLMConfig
from csia.core.llm import (
    BudgetExceeded,
    BudgetGuard,
    CostConfirmationRequired,
    CostEstimate,
    LLMClient,
    LLMRequest,
    MockBackend,
    MockRegistry,
    NonRetryableLLMError,
    Price,
    PriceTable,
    RealLLMForbidden,
    ResponseCache,
    RetryableLLMError,
    build_backend,
    confirm_cost,
    regex_responder,
)
from csia.core.llm.backends.base import Backend
from csia.core.llm.ratelimit import AsyncRateLimiter
from csia.core.llm.types import BackendResponse, Usage

FAST = {"retry_initial_s": 0.0, "retry_max_s": 0.0}


def make_client(tmp_path: Path | None = None, **cfg: object) -> LLMClient:
    config = LLMConfig(**{**FAST, **cfg})  # type: ignore[arg-type]
    registry = MockRegistry()
    registry.register(
        regex_responder("echo", r"^ECHO (.*)$", lambda r, rng: r.last_user_text[5:], where="user")
    )
    backend = MockBackend(registry, failure_rate=config.mock_failure_rate)
    cache = ResponseCache(tmp_path / "c.sqlite") if tmp_path else None
    return LLMClient(config, backend=backend, cache=cache)


def test_mock_is_deterministic_and_seed_dependent() -> None:
    c1, c2 = make_client(), make_client()
    req = LLMRequest.from_prompt("hello")
    assert c1.complete_sync(req).text == c2.complete_sync(req).text
    other = LLMRequest.from_prompt("hello", sample_index=1)
    assert c1.complete_sync(req).text != c1.complete_sync(other).text


def test_responder_registry_and_stop_sequences() -> None:
    c = make_client()
    out = c.complete_sync(LLMRequest.from_prompt("ECHO abc STOP def", stop=("STOP",)))
    assert out.text == "abc " and out.finish_reason == "stop_sequence"


def test_cache_avoids_second_backend_call(tmp_path: Path) -> None:
    c = make_client(tmp_path)
    req = LLMRequest.from_prompt("cache me", tag="t")
    first = c.complete_sync(req)
    second = c.complete_sync(req)
    assert first.text == second.text and second.cached and not first.cached
    assert c.backend.calls == 1  # type: ignore[attr-defined]
    assert c.stats.cache_hits == 1 and c.stats.requests == 1
    # the cache persists across client instances
    c2 = make_client(tmp_path)
    assert c2.complete_sync(req).cached and c2.backend.calls == 0  # type: ignore[attr-defined]


def test_retries_on_transient_failures() -> None:
    c = make_client(mock_failure_rate=0.5, max_retries=20)
    outs = c.batch_sync([LLMRequest.from_prompt(f"q{i}") for i in range(20)])
    assert all(o is not None for o in outs)
    assert c.stats.retries > 0  # with p=0.5 over 20 requests, some must have failed at least once


def test_exhausted_retries_raise() -> None:
    c = make_client(mock_failure_rate=1.0, max_retries=2)
    with pytest.raises(RetryableLLMError):
        c.complete_sync(LLMRequest.from_prompt("never"))
    assert c.stats.failures == 1


class _Boom(Backend):
    name = "boom"

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, request: LLMRequest) -> BackendResponse:
        self.calls += 1
        raise NonRetryableLLMError("bad request")


def test_non_retryable_errors_are_not_retried() -> None:
    backend = _Boom()
    c = LLMClient(LLMConfig(**FAST, max_retries=5), backend=backend)
    with pytest.raises(NonRetryableLLMError):
        c.complete_sync(LLMRequest.from_prompt("x"))
    assert backend.calls == 1


def test_budget_aborts_cleanly_with_partial_results() -> None:
    prices = PriceTable({"mock": Price(1_000_000.0, 1_000_000.0)})  # $1 per token
    budget = BudgetGuard(prices, budget_usd=300.0)
    c = LLMClient(LLMConfig(**FAST, max_tokens=50, max_concurrency=1), backend=MockBackend(), budget=budget)
    reqs = [LLMRequest.from_prompt(f"p{i}", model="mock") for i in range(10)]
    with pytest.raises(BudgetExceeded) as exc:
        c.batch_sync(reqs)
    partial = exc.value.partial_results
    assert partial is not None and 0 < sum(r is not None for r in partial) < 10
    assert budget.spent_usd <= 300.0
    # "partial" mode returns instead of raising
    c2 = LLMClient(
        LLMConfig(**FAST, max_tokens=50, max_concurrency=1),
        backend=MockBackend(),
        budget=BudgetGuard(prices, budget_usd=300.0),
    )
    res = c2.batch_sync(reqs, on_budget_exceeded="partial")
    assert any(r is None for r in res) and any(r is not None for r in res)


def test_usd_budget_refuses_unpriced_models() -> None:
    c = LLMClient(LLMConfig(**FAST), backend=MockBackend(), budget=BudgetGuard(PriceTable(), budget_usd=1.0))
    with pytest.raises(BudgetExceeded, match="no price"):
        c.complete_sync(LLMRequest.from_prompt("x", model="unknown-model"))


def test_token_budget() -> None:
    # first request reserves ~2 + 90 tokens and spends >= 15; a second reservation of 92 cannot fit in 100
    budget = BudgetGuard(PriceTable(), budget_tokens=100)
    c = LLMClient(LLMConfig(**FAST, max_tokens=90, max_concurrency=1), backend=MockBackend(), budget=budget)
    c.complete_sync(LLMRequest.from_prompt("short"))
    with pytest.raises(BudgetExceeded):
        c.complete_sync(LLMRequest.from_prompt("second"))


def test_accounting_and_cost() -> None:
    prices = PriceTable({"mock": Price(1.0, 2.0)})
    c = LLMClient(LLMConfig(**FAST), backend=MockBackend(), prices=prices)
    out = c.complete_sync(LLMRequest.from_prompt("account me", model="mock", tag="phase/x"))
    expected = (out.usage.input_tokens * 1.0 + out.usage.output_tokens * 2.0) / 1e6
    assert out.cost_usd == pytest.approx(expected)
    assert c.summary()["by_tag"]["phase/x"] == [out.usage.input_tokens, out.usage.output_tokens]


def test_concurrency_limit_is_respected() -> None:
    class Slow(Backend):
        name = "slow"

        def __init__(self) -> None:
            self.active = 0
            self.peak = 0

        async def generate(self, request: LLMRequest) -> BackendResponse:
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            return BackendResponse("ok", Usage(1, 1), "end_turn", "m")

    backend = Slow()
    c = LLMClient(LLMConfig(**FAST, max_concurrency=3), backend=backend)
    c.batch_sync([LLMRequest.from_prompt(str(i)) for i in range(12)])
    assert backend.peak == 3


def test_rate_limiter_waits_for_tokens() -> None:
    now = [0.0]
    slept: list[float] = []

    async def fake_sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    async def go() -> None:
        lim = AsyncRateLimiter(requests_per_minute=60, clock=lambda: now[0], sleep=fake_sleep)
        for _ in range(61):  # bucket holds 60; the 61st must wait ~1 s
            await lim.acquire()

    asyncio.run(go())
    assert sum(slept) == pytest.approx(1.0, rel=1e-6)


def test_sync_calls_work_repeatedly() -> None:
    c = make_client()
    for i in range(3):  # each call runs in a new event loop
        c.complete_sync(LLMRequest.from_prompt(f"loop {i}"))


def test_real_backends_are_forbidden_in_tests() -> None:
    for backend in ("anthropic", "openai", "openai_compatible"):
        with pytest.raises(RealLLMForbidden):
            build_backend(LLMConfig(backend=backend, model="x"))  # type: ignore[arg-type]


def test_cost_estimate_and_confirmation() -> None:
    prices = PriceTable({"claude-opus-5-5": Price(4.0, 20.0)})
    est = CostEstimate.for_requests("claude-opus-5-5", 1000, 1_000_000, 500_000, prices)
    assert est.usd == pytest.approx(4.0 + 10.0)
    with pytest.raises(CostConfirmationRequired):
        confirm_cost(est, threshold_usd=5.0, yes=False)
    confirm_cost(est, threshold_usd=5.0, yes=True)
    confirm_cost(est, threshold_usd=50.0, yes=False)
    unknown = CostEstimate.for_requests("nope", 1, 10, 10, prices)
    assert unknown.usd is None
    with pytest.raises(CostConfirmationRequired):
        confirm_cost(unknown, threshold_usd=100.0, yes=False)


def test_price_table_prefix_match(tmp_path: Path) -> None:
    p = tmp_path / "prices.yaml"
    p.write_text(
        "models:\n  claude-opus-5: {input_per_mtok: 5, output_per_mtok: 25}\n"
        "  claude-opus-5-5: {input_per_mtok: 4, output_per_mtok: 20}\n"
    )
    table = PriceTable.from_yaml(p)
    assert table.get("claude-opus-5-5") == Price(4, 20)
    assert table.get("claude-opus-5-preview") == Price(5, 25)
    assert table.get("gpt-x") is None


def test_client_estimate_uses_max_tokens() -> None:
    c = LLMClient(
        LLMConfig(**FAST, max_tokens=100), backend=MockBackend(), prices=PriceTable({"mock": Price(1e6, 1e6)})
    )
    est = c.estimate([LLMRequest.from_prompt("x" * 400, model="mock")])
    assert est.n_requests == 1 and est.output_tokens == 100 and est.input_tokens == 100


def test_from_config_builds_cache_and_budget(workdir: Path) -> None:
    """Works from any working directory: the default price table ships with the package."""
    client = LLMClient.from_config(LLMConfig(cache_dir=str(workdir / "cache")), CostConfig(budget_usd=1.0))
    assert client.cache is not None and client.budget is not None
    assert client.prices.get("mock-1") == Price(0.0, 0.0)  # mock backend: always free
    assert client.prices.get("claude-opus-5-5") == Price(4.0, 20.0)
    with pytest.raises(FileNotFoundError):
        LLMClient.from_config(LLMConfig(cache_dir=None), CostConfig(pricing_file=str(workdir / "nope.yaml")))


def test_anthropic_backend_request_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the request mapping with a fake SDK client (no network)."""
    from csia.core.llm.backends.anthropic_backend import AnthropicBackend

    monkeypatch.setenv("DUMMY_KEY", "sk-test")
    backend = AnthropicBackend(api_key_env="DUMMY_KEY", effort="low")
    captured: dict[str, object] = {}

    class FakeMsg:
        content = (type("B", (), {"type": "text", "text": "hi"})(),)
        usage = type("U", (), {"input_tokens": 3, "output_tokens": 2})()
        stop_reason = "end_turn"
        model = "claude-opus-5-5"

    class FakeMessages:
        async def create(self, **kwargs: object) -> FakeMsg:
            captured.update(kwargs)
            return FakeMsg()

    class FakeClient:
        messages = FakeMessages()
        beta = type("Beta", (), {"messages": FakeMessages()})()

    backend._client = FakeClient()  # type: ignore[assignment]
    req = LLMRequest.from_prompt(
        "q", system="sys", model="claude-opus-5-5", max_tokens=100, temperature=0.2, stop=("END",)
    )
    out = asyncio.run(backend.generate(req))
    assert out.text == "hi" and out.usage == Usage(3, 2)
    assert "temperature" not in captured and "top_p" not in captured  # DECISIONS D-LLM-1
    assert captured["system"] == "sys" and captured["stop_sequences"] == ["END"]
    assert captured["output_config"] == {"effort": "low"}
    assert captured["fallbacks"] == "default"
