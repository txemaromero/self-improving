"""Training configuration (docs/ARCHITECTURE.md §3.6)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from csia.core.config.schema import StrictModel


class OptimConfig(StrictModel):
    lr: float = Field(default=3e-4, gt=0)  # peak learning rate
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    no_decay_norm_and_bias: bool = True


class ScheduleConfig(StrictModel):
    kind: Literal["cosine", "constant", "linear"] = "cosine"
    warmup_ratio: float | None = Field(default=0.05, ge=0, le=1)  # e.g. 5% (Ap. A.2, §3.4.2, Ap. B.4.5)
    warmup_steps: int | None = Field(default=None, ge=0)  # overrides warmup_ratio when set
    min_lr: float = Field(default=0.0, ge=0)  # absolute floor reached at the end (e.g. 5e-5 for SBP)

    def resolve_warmup(self, total_steps: int) -> int:
        if self.warmup_steps is not None:
            return min(self.warmup_steps, total_steps)
        return round((self.warmup_ratio or 0.0) * total_steps)


class BudgetConfig(StrictModel):
    """When training stops.

    * ``steps``: a fixed number of optimizer steps;
    * ``tokens``: total tokens seen (compute-matched comparisons, §3.4.2), rounded up to whole steps;
    * ``epochs``: ``value`` passes over source ``source`` (other sources are drawn as the mixture says).
    """

    kind: Literal["steps", "tokens", "epochs"] = "steps"
    value: float = Field(default=100, gt=0)
    source: str | None = None

    @model_validator(mode="after")
    def _check(self) -> BudgetConfig:
        if self.kind == "epochs" and not self.source:
            raise ValueError("budget.kind=epochs needs budget.source")
        return self


class TrainConfig(StrictModel):
    seq_len: int = Field(default=512, gt=0)
    batch_size: int = Field(default=16, gt=0)  # sequences per optimizer step (global)
    micro_batch_size: int = Field(default=4, gt=0)  # sequences per forward pass per process
    mixing: Literal["per_batch_coin", "per_example"] = "per_batch_coin"
    mixture: dict[str, float] = Field(default_factory=dict)  # source name -> probability (normalized)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    grad_checkpointing: bool = False
    log_every: int = Field(default=10, gt=0)
    checkpoint_every: int | None = Field(default=None, gt=0)
    # export a loadable model to ``snapshots/step-XXXXXXX`` every N steps (SBP: Pair-novelty per
    # synthesizer checkpoint, Ap. B.1.1; loss-vs-compute curves, Fig. 3.3)
    snapshot_every: int | None = Field(default=None, gt=0)
    keep_checkpoints: int = Field(default=2, ge=1)
    seed: int = 0

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        if self.batch_size % self.micro_batch_size != 0:
            raise ValueError("batch_size must be a multiple of micro_batch_size")
        if any(w < 0 for w in self.mixture.values()):
            raise ValueError("mixture weights must be non-negative")
        return self
