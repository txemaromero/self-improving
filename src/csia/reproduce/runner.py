"""Run a result's steps at a scale and render it (``csia reproduce run``).

Each step runs as ``python -m csia.cli <argv>`` in a child process, so large models are freed between
steps and every step is exactly the command documented in docs/REPRODUCTION.md. Module pipelines resume
from their finished stages (``_SUCCESS``), so results that share a pipeline do not recompute it.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from csia.reproduce.extract import Context, load_extractors
from csia.reproduce.registry import ResultSpec, Step
from csia.reproduce.render import NotAvailable, write_failure, write_outputs

REPORTS_DIR = Path("reports")
WORK_DIR = Path("artifacts") / "reproduce"


class StepFailed(RuntimeError):
    pass


@dataclass
class Outcome:
    result_id: str
    scale: str
    ok: bool
    reason: str = ""
    seconds: float = 0.0
    paths: dict[str, Path] = field(default_factory=dict)


def work_dir(scale: str, result_id: str, root: Path = Path()) -> Path:
    return root / WORK_DIR / scale / result_id


def commands(steps: list[Step], work: Path) -> list[str]:
    """The commands as they ran (``{work}`` substituted), for the record next to the result."""
    return [st.shell().replace("{work}", work.as_posix()) for st in steps]


def step_argv(step: Step, work: Path, *, dry_run: bool, yes: bool) -> list[str]:
    argv = step.render(work.as_posix())
    if dry_run and step.dry_run:
        argv.append("--dry-run")
    if yes and step.confirm:
        argv.append("--yes")
    return argv


def run_steps(
    steps: list[Step],
    work: Path,
    *,
    dry_run: bool = False,
    yes: bool = False,
    cwd: Path = Path(),
    echo: Callable[[str], None] = print,
) -> float:
    """Run the steps in order; raises :class:`StepFailed` on the first non-zero exit."""
    work.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for step in steps:
        argv = step_argv(step, work, dry_run=dry_run, yes=yes)
        if dry_run and not step.dry_run:
            echo(f"[dry-run] would run: csia {' '.join(argv)}")
            continue
        echo(f"$ csia {' '.join(argv)}")
        proc = subprocess.run([sys.executable, "-m", "csia.cli", *argv], cwd=cwd, check=False)
        if proc.returncode != 0:
            raise StepFailed(f"`csia {' '.join(argv)}` exited with status {proc.returncode}")
    return time.monotonic() - start


def environment() -> dict[str, Any]:
    """Where the result was produced (recorded next to every rendered result)."""
    import os

    from csia.core.repro import RunManifest

    m = RunManifest.collect(0, {})
    pkgs = {k: m.packages[k] for k in ("torch", "transformers", "numpy") if k in m.packages}
    cpu = platform.processor() or platform.machine()
    return {
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": m.git_commit[:12] + ("+dirty" if m.git_dirty else ""),
        "platform": m.platform,
        "python": m.python,
        "cpu": f"{cpu} ({os.cpu_count()} logical cores)",
        "gpu": m.hardware.get("gpus") or "none",
        "packages": ", ".join(f"{k} {v}" for k, v in pkgs.items()),
    }


def render_result(
    spec: ResultSpec,
    scale: str,
    *,
    seconds: float | None = None,
    cwd: Path = Path(),
    reports_dir: Path | None = None,
) -> Outcome:
    """Build the result from existing run directories (no step is run)."""
    plan = spec.scales.get(scale)  # type: ignore[call-overload]
    if plan is None:
        raise ValueError(f"{spec.id} has no {scale} plan (available: {', '.join(spec.scales)})")
    out_dir = (reports_dir or cwd / REPORTS_DIR) / scale
    meta: dict[str, Any] = {
        "commands": commands(plan.steps, work_dir(scale, spec.id, cwd)),
        "steps_seconds": None if seconds is None else round(seconds, 1),
        **environment(),
    }
    fn = load_extractors().get(spec.id)
    if fn is None:
        raise KeyError(f"no extractor registered for {spec.id}")
    ctx = Context(spec=spec, scale=scale, steps=plan.steps, work=work_dir(scale, spec.id, cwd), cwd=cwd)
    try:
        rendered = fn(ctx)
    except NotAvailable as exc:
        write_failure(out_dir, spec.id, scale, str(exc), meta)
        return Outcome(spec.id, scale, ok=False, reason=str(exc), seconds=seconds or 0.0)
    heading = f"{spec.label}: {spec.title}"
    paths = write_outputs(
        rendered,
        out_dir=out_dir,
        result_id=spec.id,
        heading=heading,
        source=spec.source,
        scale=scale,
        meta=meta,
    )
    return Outcome(spec.id, scale, ok=True, seconds=seconds or 0.0, paths=paths)


def reproduce(
    spec: ResultSpec,
    scale: str,
    *,
    dry_run: bool = False,
    yes: bool = False,
    render_only: bool = False,
    cwd: Path = Path(),
    reports_dir: Path | None = None,
    echo: Callable[[str], None] = print,
) -> Outcome | None:
    """Run the steps (unless ``render_only``) and render; ``None`` for a dry run."""
    plan = spec.scales.get(scale)  # type: ignore[call-overload]
    if plan is None:
        raise ValueError(f"{spec.id} has no {scale} plan (available: {', '.join(spec.scales)})")
    seconds = None
    if not render_only:
        work = work_dir(scale, spec.id, cwd)
        try:
            seconds = run_steps(plan.steps, work, dry_run=dry_run, yes=yes, cwd=cwd, echo=echo)
        except StepFailed as exc:
            if dry_run:
                raise
            out_dir = (reports_dir or cwd / REPORTS_DIR) / scale
            meta = {"commands": commands(plan.steps, work), **environment()}
            write_failure(out_dir, spec.id, scale, str(exc), meta)
            return Outcome(spec.id, scale, ok=False, reason=str(exc))
    if dry_run:
        return None
    return render_result(spec, scale, seconds=seconds, cwd=cwd, reports_dir=reports_dir)
