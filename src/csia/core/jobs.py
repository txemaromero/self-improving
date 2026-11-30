"""Job launcher with local, Slurm and Kubernetes backends (docs/ARCHITECTURE.md §3.10).

A :class:`Job` is a command plus resources. Its id is a content hash, and a finished job leaves
``<log_dir>/<id>.result.json``; re-running the same job list therefore skips what already finished
(resume). Used by sweeps (EntiGraph scaling grid, SBP mixture sweep, ANN shards) and by the automated
researcher's worker.

Only :class:`LocalRunner` executes anything on this machine. Slurm and Kubernetes runners render their
submission files and call ``sbatch``/``kubectl``, which must exist on the submitting host.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from csia.core.repro import stable_hash


class JobStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SUBMITTED = "submitted"


@dataclass(frozen=True)
class Resources:
    cpus: int = 1
    gpus: int = 0
    memory_gb: float = 4.0
    time_limit_s: int = 3600


@dataclass(frozen=True)
class Job:
    name: str
    command: tuple[str, ...]
    workdir: str = "."
    env: tuple[tuple[str, str], ...] = ()
    resources: Resources = field(default_factory=Resources)

    @property
    def id(self) -> str:
        payload = {
            "name": self.name,
            "command": list(self.command),
            "workdir": self.workdir,
            "env": list(self.env),
        }
        return f"{self.name}-{stable_hash(payload, 10)}"

    def shell(self) -> str:
        return " ".join(shlex.quote(c) for c in self.command)


@dataclass
class JobResult:
    job_id: str
    status: JobStatus
    returncode: int | None
    log_path: str
    duration_s: float = 0.0
    external_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> JobResult:
        return cls(
            job_id=d["job_id"],
            status=JobStatus(d["status"]),
            returncode=d.get("returncode"),
            log_path=d["log_path"],
            duration_s=float(d.get("duration_s", 0.0)),
            external_id=d.get("external_id"),
        )


class JobRunner(ABC):
    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def result_path(self, job: Job) -> Path:
        return self.log_dir / f"{job.id}.result.json"

    def cached_result(self, job: Job) -> JobResult | None:
        p = self.result_path(job)
        if p.exists():
            res = JobResult.from_json(json.loads(p.read_text(encoding="utf-8")))
            if res.status == JobStatus.SUCCEEDED:
                return res
        return None

    def _record(self, job: Job, result: JobResult) -> JobResult:
        self.result_path(job).write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")
        return result

    @abstractmethod
    def run(self, jobs: Sequence[Job]) -> list[JobResult]:
        """Run (or submit) all jobs; already-succeeded jobs are returned from their result file."""


class LocalRunner(JobRunner):
    """Runs jobs as subprocesses, at most ``max_parallel`` at a time, with a hard wall-clock timeout."""

    def __init__(self, log_dir: str | Path, max_parallel: int = 1, poll_s: float = 0.2) -> None:
        super().__init__(log_dir)
        self.max_parallel = max(1, max_parallel)
        self.poll_s = poll_s

    def run(self, jobs: Sequence[Job]) -> list[JobResult]:
        results: dict[str, JobResult] = {}
        queue = []
        for job in jobs:
            cached = self.cached_result(job)
            if cached is not None:
                results[job.id] = cached
            else:
                queue.append(job)
        running: list[tuple[Job, subprocess.Popen[bytes], float, Any]] = []
        while queue or running:
            while queue and len(running) < self.max_parallel:
                job = queue.pop(0)
                log_path = self.log_dir / f"{job.id}.log"
                fh = log_path.open("wb")
                env = {**os.environ, **dict(job.env)}
                proc = subprocess.Popen(
                    list(job.command), cwd=job.workdir, env=env, stdout=fh, stderr=subprocess.STDOUT
                )
                running.append((job, proc, time.time(), fh))
            still: list[tuple[Job, subprocess.Popen[bytes], float, Any]] = []
            for job, proc, t0, fh in running:
                rc = proc.poll()
                elapsed = time.time() - t0
                if rc is None and elapsed > job.resources.time_limit_s:
                    proc.kill()
                    proc.wait()
                    fh.close()
                    results[job.id] = self._record(
                        job, JobResult(job.id, JobStatus.TIMEOUT, None, fh.name, elapsed)
                    )
                elif rc is None:
                    still.append((job, proc, t0, fh))
                else:
                    fh.close()
                    status = JobStatus.SUCCEEDED if rc == 0 else JobStatus.FAILED
                    results[job.id] = self._record(job, JobResult(job.id, status, rc, fh.name, elapsed))
            running = still
            if running:
                time.sleep(self.poll_s)
        return [results[j.id] for j in jobs]


SBATCH_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --output={log}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}G
#SBATCH --time={time}
{gpu_line}{extra}
set -euo pipefail
cd {workdir}
{env}{command}
"""


def _slurm_time(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class SlurmRunner(JobRunner):
    """Renders one sbatch script per job and submits it; does not wait (status ``submitted``)."""

    def __init__(
        self, log_dir: str | Path, *, partition: str | None = None, extra_directives: Sequence[str] = ()
    ) -> None:
        super().__init__(log_dir)
        self.partition = partition
        self.extra = list(extra_directives)

    def render(self, job: Job) -> str:
        r = job.resources
        extra = [f"#SBATCH --partition={self.partition}"] if self.partition else []
        extra += [f"#SBATCH {d}" for d in self.extra]
        env = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in job.env)
        return SBATCH_TEMPLATE.format(
            name=job.id,
            log=str(self.log_dir / f"{job.id}.log"),
            cpus=r.cpus,
            mem=max(1, int(r.memory_gb)),
            time=_slurm_time(r.time_limit_s),
            gpu_line=f"#SBATCH --gres=gpu:{r.gpus}\n" if r.gpus else "",
            extra="\n".join(extra),
            workdir=shlex.quote(job.workdir),
            env=env,
            command=job.shell(),
        )

    def run(self, jobs: Sequence[Job]) -> list[JobResult]:
        if shutil.which("sbatch") is None:
            raise RuntimeError("sbatch not found: SlurmRunner must run on a Slurm login node")
        out: list[JobResult] = []
        for job in jobs:
            cached = self.cached_result(job)
            if cached is not None:
                out.append(cached)
                continue
            script = self.log_dir / f"{job.id}.sbatch"
            script.write_text(self.render(job), encoding="utf-8")
            proc = subprocess.run(
                ["sbatch", "--parsable", str(script)], capture_output=True, text=True, check=True
            )
            out.append(
                JobResult(
                    job.id,
                    JobStatus.SUBMITTED,
                    None,
                    str(self.log_dir / f"{job.id}.log"),
                    external_id=proc.stdout.strip(),
                )
            )
        return out


class KubernetesRunner(JobRunner):
    """Renders a ``batch/v1`` Job manifest per job and applies it with kubectl (status ``submitted``)."""

    def __init__(self, log_dir: str | Path, *, image: str, namespace: str = "default") -> None:
        super().__init__(log_dir)
        self.image = image
        self.namespace = namespace

    def render(self, job: Job) -> dict[str, Any]:
        r = job.resources
        limits: dict[str, Any] = {"cpu": str(r.cpus), "memory": f"{max(1, int(r.memory_gb))}Gi"}
        if r.gpus:
            limits["nvidia.com/gpu"] = str(r.gpus)
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": job.id.lower().replace("_", "-")[:63], "namespace": self.namespace},
            "spec": {
                "backoffLimit": 0,
                "activeDeadlineSeconds": r.time_limit_s,
                "template": {
                    "spec": {
                        "restartPolicy": "Never",
                        "containers": [
                            {
                                "name": "main",
                                "image": self.image,
                                "workingDir": job.workdir,
                                "command": list(job.command),
                                "env": [{"name": k, "value": v} for k, v in job.env],
                                "resources": {"limits": limits, "requests": limits},
                            }
                        ],
                    }
                },
            },
        }

    def run(self, jobs: Sequence[Job]) -> list[JobResult]:
        if shutil.which("kubectl") is None:
            raise RuntimeError("kubectl not found: KubernetesRunner needs cluster access")
        out: list[JobResult] = []
        for job in jobs:
            cached = self.cached_result(job)
            if cached is not None:
                out.append(cached)
                continue
            manifest = self.log_dir / f"{job.id}.yaml"
            manifest.write_text(yaml.safe_dump(self.render(job), sort_keys=False), encoding="utf-8")
            subprocess.run(["kubectl", "apply", "-f", str(manifest)], check=True, capture_output=True)
            out.append(JobResult(job.id, JobStatus.SUBMITTED, None, str(manifest)))
        return out


def make_runner(kind: str, log_dir: str | Path, **kwargs: Any) -> JobRunner:
    if kind == "local":
        return LocalRunner(log_dir, **kwargs)
    if kind == "slurm":
        return SlurmRunner(log_dir, **kwargs)
    if kind == "kubernetes":
        return KubernetesRunner(log_dir, **kwargs)
    raise ValueError(f"unknown scheduler {kind!r} (local | slurm | kubernetes)")
