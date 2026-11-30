"""AI-research environment (Fig. 4.2, right): ideas are patched into a sandboxed codebase and evaluated.

Thesis pseudo-code (Fig. 4.2)::

    class AIResearchEnv(ResearchEnv):
      codebase: str; resource: str; sandbox_factory: Callable
      def context(self): return self.codebase
      def value(self, code_diff: str):
        sb = self.sandbox_factory(self.resource)
        sb.exec(f"patch {code_diff}"); sb.exec("bash run.sh"); return sb.exec("bash eval.sh")

Here ``context()`` is the task description plus the rendered baseline codebase (:func:`build_context`), and
``value``/``value_batch`` take natural-language ideas: the executor LLM turns each idea into a diff first
(§4.2.2, "the automated idea executor implements the value method of Figure 4.2", L2995–2996). The concrete
``value(code_diff)`` of the figure is :meth:`AIResearchEnv.value_of_diff`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

from csia.core.llm import LLMClient
from csia.core.storage import Storage
from csia.researcher.env.base import EnvDir, ResearchEnv, ResourceSpec, build_context, load_env
from csia.researcher.executor.config import ExecutorConfig
from csia.researcher.executor.queue import RunRecord
from csia.researcher.executor.service import Executor
from csia.researcher.sandbox import Sandbox, make_sandbox


class AIResearchEnv(ResearchEnv):
    """``value(idea)`` = execution of the executor's implementation of ``idea`` (``None`` = failed)."""

    def __init__(
        self,
        env: EnvDir | str | Path,
        client: LLMClient,
        storage_root: str | Path | Storage,
        cfg: ExecutorConfig | None = None,
        *,
        line_numbers: bool = True,
        executor: Executor | None = None,
    ) -> None:
        self.env = env if isinstance(env, EnvDir) else load_env(env)
        self.cfg = cfg or ExecutorConfig()
        self.executor = executor or Executor(self.env, client, storage_root, self.cfg)
        self.line_numbers = line_numbers  # DECISIONS D-RES-9
        self.last_records: list[RunRecord] = []

    # Fig. 4.2 fields
    @property
    def codebase(self) -> Path:
        return self.env.editable_dir

    @property
    def resource(self) -> ResourceSpec:
        return self.env.spec.resources

    def sandbox_factory(self, resource: ResourceSpec | None = None) -> Sandbox:
        """The configured sandbox (its limits come from ``resource`` at run time, see ``Limits.from_resources``)."""
        return make_sandbox(self.cfg.sandbox, image=self.env.spec.image)

    @property
    def beta(self) -> float:
        """Baseline performance β in value units (Algorithm 1)."""
        return self.env.spec.beta

    # ResearchEnv
    def context(self) -> str:
        return build_context(self.env, line_numbers=self.line_numbers)

    async def run_batch(self, ideas: Sequence[str]) -> list[RunRecord]:
        """Full records (idea, diff, logs, metric, value, status) for a batch of ideas."""
        records = await self.executor.value_batch(ideas)
        self.last_records = records
        return records

    async def value_batch(self, ideas: Sequence[str]) -> list[float | None]:
        return [r.value for r in await self.run_batch(ideas)]

    def value(self, idea: str) -> float | None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.value_batch([idea]))[0]
        raise RuntimeError(
            "AIResearchEnv.value() called inside an event loop: use `await env.value_batch([...])`"
        )

    async def value_of_diff(self, code_diff: str, *, source: str = "external") -> float | None:
        """Fig. 4.2's concrete ``value(code_diff)``: patch, run and evaluate a diff directly (no executor LLM)."""
        return (await self.executor.execute_diff(code_diff, source=source)).value


__all__ = ["AIResearchEnv"]
