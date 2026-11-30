"""Compute-matched training streams (§3.4.2).

Compute is controlled by the total number of tokens seen. Three arms share the same budget:

* **repetition baseline** — ``D_pretrain`` repeated (20× at both scales: 200B/10B, 1T/50B);
* **oracle** — a pool of unique documents as large as the budget (200B-scale) or the 482B pool, repeated
  as needed to fill 1T (B.3.1; DECISIONS D-SBP-2);
* **SBP** — ``S_pretrain`` synthetic tokens, "with the principle that we do not repeat any synthetic
  documents during training", and ``D_pretrain`` filling the rest (200B-scale: 75B synthetic = 37.5 %,
  real repeated 12.5×).

:class:`CorpusMixture` implements all three with one rule: the plan has ``steps = budget // tokens_per_step``
optimizer steps (identical for every arm), each synthetic block is drawn at most once, and real blocks are
consumed in epochs with a fresh seeded permutation per epoch. Synthetic examples are spread evenly over
training — step ``s`` holds ``⌊(s+1)·n_syn/steps⌋ − ⌊s·n_syn/steps⌋`` of them, at seeded positions — so the
plan is O(1) per step and resumable from the step number. How synthetic and real data were interleaved is
not in the thesis (DECISIONS D-SBP-13).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from csia.core.config.schema import StrictModel
from csia.core.repro import derive_seed
from csia.core.train.sources import StepDraw

REAL = "real"
SYNTHETIC = "synthetic"

REPETITION_BASELINE_FACTOR = 20  # §3.4.2: "we repeat the pretraining dataset Dpretrain 20 times"


class MixtureConfig(StrictModel):
    """Token budgets of one arm. ``synth_tokens`` = ‖S_pretrain‖ (0 for the baseline and the oracle)."""

    budget_tokens: int = Field(gt=0)
    synth_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> MixtureConfig:
        if self.synth_tokens > self.budget_tokens:
            raise ValueError("synth_tokens cannot exceed budget_tokens")
        return self


@dataclass(frozen=True)
class MixtureSummary:
    steps: int
    tokens_per_step: int
    total_tokens: int
    synthetic_examples: int
    real_examples: int
    synthetic_fraction: float
    real_repetitions: float  # passes over the real pool
    synthetic_pool_used: float  # fraction of the synthetic pool consumed (≤ 1: never repeated)

    def to_dict(self) -> dict[str, float | int]:
        return dict(self.__dict__)


class CorpusMixture:
    """Deterministic plan over two block sources, ``real`` and (optionally) ``synthetic``.

    Parameters are counts of ``seq_len``-token blocks, so the planner is independent of the storage.
    Implements :class:`csia.core.train.StepPlanner`.
    """

    def __init__(
        self,
        cfg: MixtureConfig,
        *,
        real_blocks: int,
        synth_blocks: int = 0,
        seq_len: int,
        batch_size: int,
        seed: int = 0,
    ) -> None:
        if real_blocks <= 0:
            raise ValueError("the real pool is empty")
        self.cfg = cfg
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.tokens_per_step = seq_len * batch_size
        self.seed = seed
        self._steps = cfg.budget_tokens // self.tokens_per_step
        if self._steps == 0:
            raise ValueError(f"budget_tokens={cfg.budget_tokens} is below one step ({self.tokens_per_step})")
        total = self._steps * batch_size
        self.n_syn = round(cfg.synth_tokens / seq_len) if cfg.synth_tokens else 0
        self.n_syn = min(self.n_syn, total)
        if self.n_syn > synth_blocks:
            raise ValueError(
                f"the synthetic pool has {synth_blocks} blocks but the mixture needs {self.n_syn} "
                "(synthetic documents are never repeated, §3.4.2)"
            )
        if self.n_syn == total:
            raise ValueError("the mixture leaves no room for real data")
        self.n_real = total - self.n_syn
        self.real_blocks = real_blocks
        self.synth_blocks = synth_blocks
        self.names = [REAL, SYNTHETIC] if self.n_syn else [REAL]
        self._syn_perm: npt.NDArray[np.int64] | None = None
        self._real_perm: dict[int, npt.NDArray[np.int64]] = {}

    # ----------------------------------------------------------------- StepPlanner
    @property
    def total_steps(self) -> int:
        return self._steps

    @property
    def total_tokens(self) -> int:
        return self._steps * self.tokens_per_step

    def synthetic_before(self, step: int) -> int:
        """Synthetic examples in steps ``[0, step)``."""
        return (step * self.n_syn) // self._steps

    def real_before(self, step: int) -> int:
        return step * self.batch_size - self.synthetic_before(step)

    def epochs_seen(self, step: int) -> dict[str, float]:
        out = {REAL: self.real_before(step) / self.real_blocks}
        if self.n_syn:
            out[SYNTHETIC] = self.synthetic_before(step) / self.synth_blocks
        return out

    def _synthetic_index(self, k: int) -> int:
        if self._syn_perm is None:
            rng = np.random.default_rng(derive_seed(self.seed, "sbp-synthetic-order"))
            self._syn_perm = rng.permutation(self.synth_blocks).astype(np.int64)
        return int(self._syn_perm[k])

    def _real_index(self, k: int) -> int:
        epoch, pos = divmod(k, self.real_blocks)
        if epoch not in self._real_perm:
            if len(self._real_perm) > 4:
                self._real_perm.clear()
            rng = np.random.default_rng(derive_seed(self.seed, "sbp-real-epoch", epoch))
            self._real_perm[epoch] = rng.permutation(self.real_blocks).astype(np.int64)
        return int(self._real_perm[epoch][pos])

    def step(self, step: int) -> StepDraw:
        if not 0 <= step < self._steps:
            raise IndexError(step)
        s0, s1 = self.synthetic_before(step), self.synthetic_before(step + 1)
        r0 = self.real_before(step)
        n_s = s1 - s0
        rng = np.random.default_rng(derive_seed(self.seed, "sbp-step-layout", step))
        is_syn = np.zeros(self.batch_size, dtype=bool)
        is_syn[rng.choice(self.batch_size, size=n_s, replace=False)] = True
        items: list[tuple[str, int]] = []
        si, ri = s0, r0
        for flag in is_syn:
            if flag:
                items.append((SYNTHETIC, self._synthetic_index(si)))
                si += 1
            else:
                items.append((REAL, self._real_index(ri)))
                ri += 1
        return StepDraw(tuple(items))

    # ----------------------------------------------------------------- reporting
    def summary(self) -> MixtureSummary:
        total = self._steps * self.batch_size
        return MixtureSummary(
            steps=self._steps,
            tokens_per_step=self.tokens_per_step,
            total_tokens=self.total_tokens,
            synthetic_examples=self.n_syn,
            real_examples=self.n_real,
            synthetic_fraction=self.n_syn / total,
            real_repetitions=self.n_real / self.real_blocks,
            synthetic_pool_used=(self.n_syn / self.synth_blocks) if self.synth_blocks else 0.0,
        )


def arm_budgets(arm: str, *, budget_tokens: int, synth_tokens: int = 0) -> MixtureConfig:
    """Budgets of the three arms of §3.4.2 (the oracle and the baseline have no synthetic data)."""
    if arm in ("baseline", "oracle"):
        return MixtureConfig(budget_tokens=budget_tokens, synth_tokens=0)
    if arm == "sbp":
        return MixtureConfig(budget_tokens=budget_tokens, synth_tokens=synth_tokens)
    raise ValueError(f"unknown arm {arm!r}")
