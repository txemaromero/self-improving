"""Scaling experiment (§2.4.2, Fig. 2.2).

1. Generate (or reuse) the full synthetic corpus once (stages ``data`` + ``synth``).
2. For every size in ``scale.grid_tokens``, launch an independent ``csia entigraph run`` that reuses the
   corpus (``synth.method=existing``), subsamples it without replacement to that size, continues
   pretraining and evaluates. Jobs go through :mod:`csia.core.jobs` (local / Slurm / Kubernetes).
3. Collect accuracy vs. synthetic tokens; the curve can then be fitted with the mixture-of-exponentials
   form of §2.7.3 / Ap. A.5.1 (``csia.entigraph.theory``).

Resuming: a grid point whose job already succeeded (``scale_jobs/<job id>.result.json``) is not launched
again, and a relaunched job skips its finished stages (``_SUCCESS``). ``resume=False`` drops those job
results and passes ``--no-resume`` to every job. :func:`scale_plan` is the ``--dry-run`` view of the grid.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from csia.core.jobs import Job, JobResult, JobStatus, Resources, make_runner
from csia.core.repro import stable_hash
from csia.core.run import run_dir_for
from csia.core.train import MixturePlan
from csia.entigraph.config import EntiGraphRunConfig
from csia.entigraph.train.cpt import REPLAY, SYNTHETIC


def scale_jobs(
    config_path: str | Path,
    cfg: EntiGraphRunConfig,
    overrides: list[str],
    corpus_dir: str,
    *,
    resume: bool = True,
) -> list[Job]:
    s = cfg.scale
    res = Resources(cpus=s.cpus, gpus=s.gpus, memory_gb=s.memory_gb, time_limit_s=s.time_limit_s)
    # The job id hashes the workdir: resolve it so that "c:\x" and "C:\x" (same Windows directory, spelled as
    # the shell that started csia spelled it) do not make a finished grid point look new.
    workdir = str(Path.cwd().resolve())
    jobs = []
    for n in s.grid_tokens:
        args = [
            sys.executable,
            "-m",
            "csia.cli",
            "entigraph",
            "run",
            "--config",
            str(config_path),
            *[x for o in overrides for x in ("--set", o)],
            "--set",
            "synth.method=existing",
            "--set",
            f"synth.corpus_dir={corpus_dir}",
            "--set",
            f"synth.subsample_tokens={n}",
            "--set",
            f"run.run_id={grid_run_id(cfg, n)}",
            *([] if resume else ["--no-resume"]),
        ]
        jobs.append(Job(f"entigraph-scale-{n}", tuple(args), workdir=workdir, resources=res))
    return jobs


def grid_run_id(cfg: EntiGraphRunConfig, n_tokens: int) -> str:
    """Run id of one grid point: its size and the hash of the grid's own config (without ``run_id``).

    The hash keeps two grids that share ``run.name`` but differ in anything else (generator, model, data)
    from overwriting each other's points, and keeps :func:`collect` from reading another grid's results.
    """
    payload = cfg.model_dump(mode="json")
    payload["run"].pop("run_id", None)
    return f"scale-{n_tokens}-{stable_hash(payload, 8)}"


def scale_run_dir(cfg: EntiGraphRunConfig, n_tokens: int) -> Path:
    return run_dir_for(
        cfg.model_copy(update={"run": cfg.run.model_copy(update={"run_id": grid_run_id(cfg, n_tokens)})}),
        "entigraph",
    )


def collect(cfg: EntiGraphRunConfig, model: str = "cpt") -> list[dict[str, Any]]:
    """One row per grid size with the measured accuracy (missing runs are reported as such)."""
    rows = []
    for n in cfg.scale.grid_tokens:
        summary = scale_run_dir(cfg, n) / "reports" / "summary.json"
        if not summary.exists():
            rows.append({"tokens": n, "status": "missing"})
            continue
        data = json.loads(summary.read_text(encoding="utf-8"))
        qa = data["qa"].get(model, {})
        rows.append(
            {
                "tokens": n,
                "synthetic_tokens_used": data["synth"].get("synthetic_tokens"),
                "accuracy": qa.get("accuracy"),
                "ci": [qa.get("ci_low"), qa.get("ci_high")],
                "status": "ok",
            }
        )
    return rows


def run_scale(
    config_path: str | Path,
    cfg: EntiGraphRunConfig,
    overrides: list[str],
    corpus_dir: str,
    log_dir: str | Path,
    *,
    resume: bool = True,
) -> list[dict[str, Any]]:
    s = cfg.scale
    kwargs: dict[str, Any] = {}
    if s.runner == "local":
        kwargs["max_parallel"] = s.max_parallel
    elif s.runner == "slurm":
        kwargs["partition"] = s.slurm_partition
    elif s.k8s_image:
        kwargs["image"] = s.k8s_image
    else:
        raise ValueError("scale.runner=kubernetes needs scale.k8s_image")
    runner = make_runner(s.runner, log_dir, **kwargs)
    jobs = scale_jobs(config_path, cfg, overrides, corpus_dir, resume=resume)
    if not resume:  # the runner returns succeeded jobs from their result file: forget them
        for job in jobs:
            runner.result_path(job).unlink(missing_ok=True)
    results = runner.run(jobs)
    rows = collect(cfg)
    for row, r in zip(rows, results, strict=True):
        row["job_status"] = r.status.value
        row["log"] = r.log_path
    return rows


def finished_points(jobs: list[Job], log_dir: str | Path) -> list[bool]:
    """Whether each job already succeeded (what the runner would reuse); reads only, creates nothing."""
    out = []
    for job in jobs:
        path = Path(log_dir) / f"{job.id}.result.json"
        ok = path.exists() and (
            JobResult.from_json(json.loads(path.read_text(encoding="utf-8"))).status == JobStatus.SUCCEEDED
        )
        out.append(ok)
    return out


def scale_plan(cfg: EntiGraphRunConfig) -> list[dict[str, Any]]:
    """CPT steps and tokens of every grid point, as :func:`csia.entigraph.train.cpt.run_cpt` would plan them.

    A point of ``n`` synthetic tokens is taken as ``ceil(n / seq_len)`` packed blocks: the subsample counts
    estimated tokens and packing uses the real tokenizer, so steps and tokens are approximate. A point above
    the size of the generated corpus trains on the whole corpus.
    """
    c = cfg.cpt
    use_replay = c.mixture.get(REPLAY, 0.0) > 0
    train_cfg = c
    if not use_replay and c.mixture:
        train_cfg = c.model_copy(update={"mixture": {SYNTHETIC: 1.0}})  # as run_cpt does without replay
    rows = []
    for n in cfg.scale.grid_tokens:
        sizes = {SYNTHETIC: max(1, math.ceil(n / c.seq_len))}
        if use_replay:
            sizes[REPLAY] = max(1, cfg.replay.max_tokens // c.seq_len)
        plan = MixturePlan(train_cfg, sizes)
        rows.append(
            {
                "synthetic_tokens": n,
                "cpt_steps": plan.total_steps,
                "cpt_tokens": plan.total_tokens,
                "source_fraction": plan.source_fraction(),
            }
        )
    return rows


def render_scale_plan(
    rows: list[dict[str, Any]], finished: list[bool] | None = None, tokens_per_s: float | None = None
) -> str:
    """Text table for ``csia entigraph scale --dry-run``."""
    head = f"  {'synthetic tokens':>16} | {'CPT steps':>9} | {'CPT tokens':>14}"
    if tokens_per_s:
        head += f" | hours at {tokens_per_s:,.0f} tok/s"
    if finished is not None:
        head += " | status"
    lines = [head]
    for i, r in enumerate(rows):
        line = f"  {r['synthetic_tokens']:>16,} | {r['cpt_steps']:>9,} | {r['cpt_tokens']:>14,}"
        if tokens_per_s:
            line += f" | {r['cpt_tokens'] / tokens_per_s / 3600:>10.1f}"
        if finished is not None:
            line += " | " + ("done (reused)" if finished[i] else "to run")
        lines.append(line)
    total = sum(r["cpt_tokens"] for r in rows)
    lines.append(f"  total CPT tokens: {total:,}")
    if tokens_per_s:
        lines.append(f"  total hours at {tokens_per_s:,.0f} tok/s: {total / tokens_per_s / 3600:,.1f}")
    return "\n".join(lines)
