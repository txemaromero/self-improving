"""Wiring of a researcher run: clients, executor, evaluator, cost estimates and the run directories.

Layout of a run directory (``<storage_root>/researcher/<name>/<name>-<hash>/``)::

    executor/      storage of the executor services: ideas/, pending/, results/, logs, queue/queue.sqlite
    search/        Algorithm 1 epochs (csia.researcher.search.store)
    best_of_n/     best-of-N pool
    rl/            RL epochs
    reports/       report.md, trajectories.jsonl, summary.json
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from csia.core.llm import CostEstimate, LLMClient, estimate_tokens
from csia.researcher.config import ResearcherRunConfig
from csia.researcher.env.base import EnvDir, build_context, load_env
from csia.researcher.executor.queue import RunRecord
from csia.researcher.executor.service import Executor
from csia.researcher.search.evaluator import Evaluation


def make_client(llm: Any, cfg: ResearcherRunConfig) -> LLMClient:
    if llm.backend == "mock":
        import csia.researcher.mock  # noqa: F401 - registers the researcher responders
    return LLMClient.from_config(llm, cfg.cost)


def pricing_client(llm: Any, cfg: ResearcherRunConfig) -> LLMClient:
    """A client that only prices requests (``--dry-run``): no backend, cache or credentials are needed.

    ``make_client`` builds the real backend, and the OpenAI SDK refuses to construct a client without an API
    key, so a ``--dry-run`` of a GPT-5 configuration failed offline. Prices follow ``LLMClient.from_config``.
    """
    from csia.core.llm import MockBackend, Price, PriceTable
    from csia.core.llm.client import DEFAULT_PRICING

    prices = PriceTable.from_yaml(cfg.cost.pricing_file or DEFAULT_PRICING)
    if llm.backend == "mock":  # a simulated model never costs money, whatever its name
        prices.prices.setdefault(llm.model, Price(0.0, 0.0))
    return LLMClient(llm, backend=MockBackend(), prices=prices)


class ExecutorEvaluator:
    """:class:`csia.researcher.search.Evaluator` over the automated executor (§4.2.2)."""

    def __init__(self, executor: Executor) -> None:
        self.executor = executor

    async def evaluate(self, ideas: list[str] | Any) -> list[Evaluation]:
        records = await self.executor.value_batch(list(ideas))
        return [to_evaluation(r) for r in records]


def to_evaluation(r: RunRecord) -> Evaluation:
    return Evaluation(
        value=r.value,
        metric=r.metric,
        status=r.status,
        reason=r.reason,
        extra={
            "idea_id": r.idea_id,
            "diff": r.diff,
            "chosen_sample": r.chosen_sample,
            "run_key": r.run_key,
            "durations": r.durations,
            "paths": r.paths,
        },
    )


def make_executor(cfg: ResearcherRunConfig, run_dir: Path, env: EnvDir | None = None) -> Executor:
    env = env or load_env(cfg.env)
    client = make_client(cfg.executor_llm_config(), cfg)
    return Executor(env, client, run_dir / "executor", cfg.executor)


# --------------------------------------------------------------------------- cost estimates
def _cost(client: LLMClient, n_requests: int, in_tokens: int, out_tokens: int) -> CostEstimate:
    return CostEstimate.for_requests(
        client.config.model, n_requests, n_requests * in_tokens, n_requests * out_tokens, client.prices
    )


def estimate_search_cost(
    cfg: ResearcherRunConfig, *, method: str = "search", include_judge: bool = False
) -> dict[str, CostEstimate]:
    """Upper-bound-ish LLM cost: ideator calls and executor diffs (all samples, all revisions).

    The Table 4.2 judge is only called by ``analyze``; ``include_judge`` adds its cost over the planned ideas
    (used by ``analyze --dry-run`` before anything ran).
    """
    env = load_env(cfg.env)
    ctx_tokens = estimate_tokens(build_context(env))
    ide = pricing_client(cfg.ideator.llm, cfg)
    exe = pricing_client(cfg.executor_llm_config(), cfg)
    n_ideas = cfg.best_of_n.n if method == "best_of_n" else cfg.search.batch_size * cfg.search.num_batches
    if method == "best_of_n" and cfg.best_of_n.budgets:
        n_ideas = max(cfg.best_of_n.budgets)
    if method == "rl":  # the ideator is the trained policy (local or Tinker): only executions are priced here
        n_ideas = cfg.rl.epochs * cfg.rl.group_size
    k = cfg.ideator.ideas_per_call
    ide_out = cfg.ideator.max_tokens or ide.config.max_tokens
    calls = math.ceil(n_ideas / k) + (
        cfg.search.num_batches - 1 if method == "search" else 0
    )  # exploit/explore split
    ideas_prompt = ctx_tokens + (cfg.ideator.context_budget_tokens // 2 if method == "search" else 0)
    impl = cfg.executor.implementer
    exe_out = impl.max_tokens or exe.config.max_tokens
    exe_requests = n_ideas * impl.n_samples * (1 + impl.max_revisions)
    out = {
        "executor (upper bound: every sample revised twice)": _cost(
            exe, exe_requests, ctx_tokens + 200, exe_out
        ),
    }
    if method != "rl":
        out["ideator"] = _cost(ide, calls, ideas_prompt, ide_out)
    if include_judge and cfg.analysis.classify:
        judge = pricing_client(cfg.judge_llm_config(), cfg)
        out["judge (Table 4.2)"] = _cost(judge, n_ideas, ctx_tokens + 200, 128)
    return out


def total_cost(parts: dict[str, CostEstimate]) -> CostEstimate:
    total = CostEstimate(usd=0.0)
    for v in parts.values():
        total = total + v
    return total
