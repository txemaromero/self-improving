"""Exploitation-rate schedules a(t) for Algorithm 1 (§4.5.1).

The thesis: "We start with 50% exploitation and 50% exploration at epoch 1 and gradually anneal the
exploration rate and increase the exploitation ratio in later epochs" (L3306–3307). It gives no functional
form or cap (DECISIONS D-RES-5). Default: the stepped schedule observed in the official code,
``a(t) = min(a1 + step·⌊t/every⌋, a_max)`` = min(50 + 10·⌊t/2⌋, 80) — a reference, not the thesis.
Alternatives: ``linear`` / ``cosine`` from a1 at t=1 to a_max at the last epoch, and ``constant``.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from csia.core.config.schema import StrictModel


class ScheduleConfig(StrictModel):
    kind: Literal["stepped", "linear", "cosine", "constant"] = "stepped"
    a1: float = Field(default=50.0, ge=0.0, le=100.0)  # L3306: 50 % exploitation at epoch 1
    a_max: float = Field(default=80.0, ge=0.0, le=100.0)  # D-RES-5 (the prompt suggested 90 %)
    step: float = Field(default=10.0, ge=0.0)  # stepped only
    every: int = Field(default=2, gt=0)  # stepped only

    @model_validator(mode="after")
    def _check(self) -> ScheduleConfig:
        if self.a_max < self.a1:
            raise ValueError("a_max must be >= a1 (exploitation increases over epochs)")
        return self


def exploitation_rate(cfg: ScheduleConfig, t: int, T: int) -> float:
    """a(t) in percent for search epoch ``t`` ∈ {1, …, T} (Algorithm 1 indexing)."""
    if not 1 <= t <= max(T, 1):
        raise ValueError(f"epoch {t} outside 1..{T}")
    if cfg.kind == "constant":
        return cfg.a1
    if cfg.kind == "stepped":
        return min(cfg.a1 + cfg.step * (t // cfg.every), cfg.a_max)
    frac = 0.0 if T <= 1 else (t - 1) / (T - 1)
    if cfg.kind == "linear":
        return cfg.a1 + (cfg.a_max - cfg.a1) * frac
    return cfg.a1 + (cfg.a_max - cfg.a1) * (1 - math.cos(math.pi * frac)) / 2


def split_batch(a: float, n: int, *, have_positives: bool) -> tuple[int, int]:
    """Algorithm 1, line 7: N_exp = ⌊(a/100)·N⌋, N_expl = N − N_exp (D-RES-3). With an empty D⁺ the whole
    epoch is exploration (D-RES-3, our choice)."""
    n_exp = math.floor(a / 100.0 * n + 1e-9) if have_positives else 0
    return n_exp, n - n_exp
