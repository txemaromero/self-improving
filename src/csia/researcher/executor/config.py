"""Configuration of the automated idea executor (§4.2.2, Fig. 4.1).

Numbers from the thesis carry their line in ``memoria.txt``; everything else is our own default (the thesis does
not specify it) and is listed in the final report / DECISIONS.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.researcher.sandbox.base import SandboxConfig


class ImplementerConfig(StrictModel):
    """Idea → code diff (the "Implementer" of Fig. 4.1)."""

    n_samples: int = Field(default=10, ge=1)  # "sample 10 code diff files in parallel" (§4.2.2, L3005–3006)
    max_revisions: int = Field(default=2, ge=0)  # "self-revision for a maximum of 2 times" (L3007–3008)
    model: str | None = None  # executor LLM; None = the client's model (self-execution, §4.3.1)
    max_tokens: int | None = None  # None = the client's default
    temperature: float | None = None
    line_numbers: bool = True  # codebase rendered with line numbers (DECISIONS D-RES-9)
    implement_prompt: str = "implement_v1"
    revise_prompt: str = "revise_v1"
    # Hunk bodies are delimited structurally and miscounted "@@" headers corrected (our choice; GNU patch is
    # itself lenient with short hunks). Context mismatches still fail and go back to the model.
    repair_hunk_counts: bool = True
    # Once a lower-index sample has succeeded, higher-index samples cannot be selected (D-RES-10), so their
    # remaining revisions are skipped. The choice is unaffected; only the recorded attempts differ.
    skip_unneeded_revisions: bool = True
    max_concurrent_ideas: int = Field(default=8, ge=1)
    max_diff_bytes: int = Field(default=1_000_000, gt=0)
    max_diff_files: int = Field(default=64, gt=0)
    previous_answer_chars: int = Field(default=20_000, gt=0)  # raw answer echoed back when no diff was found
    patch_timeout_s: float = Field(default=60.0, gt=0)
    poll_s: float = Field(default=10.0, ge=0)  # distributed mode: how often the ideas/ inbox is polled


class SchedulerConfig(StrictModel):
    """Pending codebases → jobs (the "Scheduler" of Fig. 4.1: "at a set clock frequency…", L3011–3013)."""

    poll_s: float = Field(default=30.0, ge=0)  # the thesis gives no frequency
    runner: Literal["inprocess", "local", "slurm", "kubernetes"] = "inprocess"
    max_parallel: int = Field(default=1, ge=1)  # concurrent executions (in-process / LocalRunner)
    python: str | None = None  # interpreter for "python -m csia.researcher.executor.worker"; None = this one
    slurm_partition: str | None = None
    slurm_directives: list[str] = Field(default_factory=list)
    k8s_image: str | None = None
    k8s_namespace: str = "default"
    lease_margin_s: float = Field(default=300.0, ge=0)  # a claimed run is re-queued if its worker vanishes


class WorkerConfig(StrictModel):
    """Job → result (the "Worker" of Fig. 4.1, L3015–3019)."""

    work_dir: str | None = None  # parent of the per-run work directories (default: system temp)
    env_data_dir: str | None = None  # root of the prepared environment data; None = $CSIA_ENV_DATA
    keep_work: bool = False
    poll_s: float = Field(default=5.0, ge=0)
    # Mount the protected copy (read-only) during the run too. Off by default: the candidate then never sees
    # the evaluator or the validation data. Needed by environments that validate during training (GRPO's
    # "max accuracy … during training", L2985).
    mount_protected_during_run: bool = False
    # Plausibility range of the evaluator's metric; values outside count as failures (outlier check, D-RES-8).
    metric_range: tuple[float, float] | None = None
    max_zip_bytes: int = Field(default=512 * 2**20, gt=0)
    max_extracted_bytes: int = Field(default=2 * 2**30, gt=0)
    max_zip_entries: int = Field(default=20_000, gt=0)
    log_tail_chars: int = Field(default=4000, gt=0)
    wandb: bool = False  # mirror results to wandb through csia.core.logging.MetricsLogger (L3016–3017)
    wandb_project: str = "csia-researcher"


class ExecutorConfig(StrictModel):
    implementer: ImplementerConfig = Field(default_factory=ImplementerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    queue_path: str | None = None  # SQLite queue; None = <storage root>/queue/queue.sqlite (local storage)
    collect_timeout_s: float | None = None  # value_batch: give up waiting for external runners after this


__all__ = ["ExecutorConfig", "ImplementerConfig", "SchedulerConfig", "WorkerConfig"]
