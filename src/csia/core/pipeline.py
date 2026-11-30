"""Resumable multi-stage pipelines (docs/ARCHITECTURE.md §3.12).

Each stage writes ``<run_dir>/stages/<name>/_SUCCESS`` with the hash of its configuration and the
outputs it returned. With ``resume=True`` a stage whose marker exists *and* whose config hash is
unchanged is skipped and its recorded outputs are reused; changing a stage's config invalidates that
stage and every later one. A stage that re-runs for any reason other than "not run yet" starts from an
empty directory (DECISIONS D-CORE-8); an interrupted stage keeps its files so that it can resume.
``dry_run`` prints the plan (and cost estimates) without running anything.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.core.llm.budget import CostEstimate
from csia.core.repro import stable_hash

log = logging.getLogger(__name__)
NOT_RUN_YET = "not run yet"

MARKER = "_SUCCESS"


@dataclass
class StageContext:
    run_dir: Path
    stage_dir: Path
    outputs: dict[str, dict[str, Any]]  # outputs of the stages that already ran/skipped

    def output(self, stage: str, key: str) -> Any:
        return self.outputs[stage][key]


StageFn = Callable[[StageContext], dict[str, Any] | None]


@dataclass
class Stage:
    name: str
    fn: StageFn
    config: Any = None  # anything JSON-serialisable that determines the stage's result
    estimate: Callable[[], CostEstimate] | None = None
    description: str = ""


@dataclass
class StagePlan:
    name: str
    action: str  # "run" | "skip"
    reason: str
    estimate: CostEstimate | None = None


@dataclass
class PipelineResult:
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    ran: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    plan: list[StagePlan] = field(default_factory=list)


class Pipeline:
    def __init__(self, run_dir: str | Path, stages: Sequence[Stage]) -> None:
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate stage names: {names}")
        self.run_dir = Path(run_dir)
        self.stages = list(stages)

    def _marker(self, stage: Stage) -> Path:
        return self.run_dir / "stages" / stage.name / MARKER

    @staticmethod
    def _hash(stage: Stage, upstream: str) -> str:
        return stable_hash({"config": stage.config, "upstream": upstream})

    def _selected(self, stop_after: str | None) -> list[Stage]:
        if stop_after is None:
            return self.stages
        names = [s.name for s in self.stages]
        if stop_after not in names:
            raise ValueError(f"unknown stage {stop_after!r}; stages: {names}")
        return self.stages[: names.index(stop_after) + 1]

    def plan(self, *, resume: bool = True, stop_after: str | None = None) -> list[StagePlan]:
        out: list[StagePlan] = []
        upstream = ""
        invalidated = False
        for s in self._selected(stop_after):
            h = self._hash(s, upstream)
            marker = self._marker(s)
            est = s.estimate() if s.estimate else None
            if not resume:
                out.append(StagePlan(s.name, "run", "--no-resume", est))
            elif invalidated:
                out.append(StagePlan(s.name, "run", "an earlier stage will re-run", est))
            elif marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("config_hash") == h:
                out.append(StagePlan(s.name, "skip", "completed with the same config"))
            else:
                reason = "config changed" if marker.exists() else NOT_RUN_YET
                out.append(StagePlan(s.name, "run", reason, est))
                invalidated = True
            upstream = h
        return out

    def run(
        self, *, resume: bool = True, dry_run: bool = False, stop_after: str | None = None
    ) -> PipelineResult:
        """Run the stages in order (up to and including ``stop_after`` if given)."""
        result = PipelineResult(plan=self.plan(resume=resume, stop_after=stop_after))
        if dry_run:
            return result
        upstream = ""
        for s, p in zip(self._selected(stop_after), result.plan, strict=True):
            h = self._hash(s, upstream)
            upstream = h
            marker = self._marker(s)
            if p.action == "skip":
                data = json.loads(marker.read_text(encoding="utf-8"))
                result.outputs[s.name] = data.get("outputs", {})
                result.skipped.append(s.name)
                log.info("stage %s: skipped (%s)", s.name, p.reason)
                continue
            stage_dir = marker.parent
            if stage_dir.exists() and p.reason != NOT_RUN_YET:
                # config changed, upstream re-ran or --no-resume: never mix outputs (or trainer checkpoints)
                # of another configuration; an interrupted stage ("not run yet") keeps its files to resume
                shutil.rmtree(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
            if marker.exists():
                marker.unlink()
            log.info("stage %s: running (%s)", s.name, p.reason)
            t0 = time.time()
            outputs = s.fn(StageContext(self.run_dir, stage_dir, result.outputs)) or {}
            result.outputs[s.name] = outputs
            marker.write_text(
                json.dumps(
                    {"config_hash": h, "outputs": outputs, "seconds": round(time.time() - t0, 3)},
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            result.ran.append(s.name)
        return result


def render_plan(plan: Sequence[StagePlan]) -> str:
    lines = []
    total = CostEstimate(usd=0.0)
    for p in plan:
        est = ""
        if p.estimate is not None:
            est = f" — {p.estimate.render()}"
            total = total + p.estimate
        lines.append(f"  [{p.action:>4}] {p.name}: {p.reason}{est}")
    lines.append(f"  total: {total.render()}")
    return "\n".join(lines)
