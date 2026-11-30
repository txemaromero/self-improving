"""What the search loops need from an environment: a batched, asynchronous ``value`` with full records.

:class:`csia.researcher.env.base.ResearchEnv` returns bare values; the automated executor (§4.2.2) also
returns the diff, the logs and the failure reason, which the search persists ("observe the performance of
all submitted ideas with full training logs", L3020–3021). :class:`Evaluation` carries both.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from csia.researcher.env.base import ResearchEnv


@dataclass
class Evaluation:
    value: float | None  # higher is better; None = failed execution
    metric: float | None = None  # the environment's raw metric (e.g. the validation loss)
    status: str = "ok"
    reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.value is not None and math.isfinite(self.value)


class Evaluator(Protocol):
    async def evaluate(self, ideas: Sequence[str]) -> list[Evaluation]: ...


class EnvEvaluator:
    """Adapter for any :class:`ResearchEnv` (values only)."""

    def __init__(self, env: ResearchEnv) -> None:
        self.env = env

    async def evaluate(self, ideas: Sequence[str]) -> list[Evaluation]:
        values = await self.env.value_batch(ideas)
        return [Evaluation(v, status="ok" if v is not None else "failed") for v in values]
