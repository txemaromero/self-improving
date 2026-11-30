"""Scheduler: pending codebases → jobs (§4.2.2, Fig. 4.1).

Thesis (L3011–3013): "At a set clock frequency, the scheduler downloads new codebases from the cloud. If a
codebase has not been executed, the scheduler examines its resource requirements and prepares a job
configuration for submission."

* one poll (:meth:`Scheduler.poll_once`) lists ``pending/*.json`` (written after their zip, so complete), downloads
  each new codebase, checks its hash and computes ``run_key`` = hash(zip, environment digest);
* idempotency: a ``run_key`` already queued, running or finished (queue or ``runs/<run_key>/result.json``) is
  never run again; the new idea is attached to the existing run;
* resources come from the environment's ``resources.yaml``; the job goes to the in-process queue (claimed by
  :func:`csia.researcher.executor.worker.work_loop` or by :class:`~csia.researcher.executor.service.Executor`),
  or to a ``csia.core.jobs`` runner (local processes, Slurm, Kubernetes) running
  ``python -m csia.researcher.executor.worker --job <file>``;
* finished runs are reconciled into ``results/<idea_id>.json`` for every idea attached to them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.core.jobs import Job, JobRunner, Resources, make_runner
from csia.core.storage import Storage, get_storage
from csia.researcher.env.base import EnvDir, load_env
from csia.researcher.executor.config import ExecutorConfig
from csia.researcher.executor.queue import (
    PENDING,
    ExecQueue,
    Status,
    build_record,
    default_queue_path,
    env_digest,
    make_run_key,
    now,
    read_json,
    reconcile,
    result_path,
    run_result_path,
    write_json,
)
from csia.researcher.executor.worker import JobSpec

log = logging.getLogger(__name__)


@dataclass
class SchedulePoll:
    """What one poll did."""

    new_submissions: list[str] = field(default_factory=list)
    new_runs: list[str] = field(default_factory=list)
    reused_runs: list[str] = field(default_factory=list)
    dispatched: list[str] = field(default_factory=list)
    reconciled: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def idle(self) -> bool:
        return not (self.new_submissions or self.dispatched or self.reconciled or self.errors)


class Scheduler:
    def __init__(self, storage: Storage, queue: ExecQueue, cfg: ExecutorConfig | None = None) -> None:
        self.storage = storage
        self.queue = queue
        self.cfg = cfg or ExecutorConfig()
        self._envs: dict[str, EnvDir] = {}
        self._lock = threading.Lock()
        self._runner: JobRunner | None = None

    # ------------------------------------------------------------------ helpers
    def env_for(self, meta: dict[str, Any]) -> EnvDir:
        info = meta["env"]
        key = f"{info['name']}\0{info.get('root', '')}"
        if key not in self._envs:
            root = Path(info.get("root", ""))
            env = load_env(root) if (root / "resources.yaml").is_file() else load_env(info["name"])
            self._envs[key] = env
        return self._envs[key]

    def job_for(self, meta: dict[str, Any], env: EnvDir, run_key: str, zip_sha: str) -> JobSpec:
        r = env.spec.resources
        return JobSpec(
            run_key=run_key,
            idea_id=meta["idea_id"],
            storage_root=self.storage.root,
            zip_path=meta["zip_path"],
            zip_sha256=zip_sha,
            env_name=env.spec.name,
            env_root=str(env.root),
            env_digest=meta["env"]["digest"],
            protected_hashes=dict(meta["env"]["protected_hashes"]),
            executor_backend=str(meta.get("executor", {}).get("backend", "unknown")),
            lease_s=float(r.time_limit_s + r.eval_time_limit_s + self.cfg.scheduler.lease_margin_s),
            created=now(),
            idea=meta["idea"],
            diff=meta.get("diff") or "",
            resources=r.model_dump(),
            sandbox=self.cfg.sandbox.model_dump(),
            worker=self.cfg.worker.model_dump(),
        )

    def _fail(self, meta: dict[str, Any], status: Status, reason: str) -> None:
        write_json(
            self.storage,
            result_path(meta["idea_id"]),
            build_record(meta, None, status=status.value, reason=reason),
        )

    # ------------------------------------------------------------------ one poll
    def poll_once(self) -> SchedulePoll:
        with self._lock:  # one poll at a time per process
            return self._poll()

    def _poll(self) -> SchedulePoll:
        poll = SchedulePoll()
        poll.reconciled += reconcile(self.storage, self.queue)
        new_jobs: list[JobSpec] = []
        for path in self.storage.list(f"{PENDING}/"):
            if not path.endswith(".json"):
                continue
            idea_id = Path(path).stem
            if self.queue.has_submission(idea_id) or self.storage.exists(result_path(idea_id)):
                continue
            try:
                meta = read_json(self.storage, path)
                data = self.storage.read_bytes(meta["zip_path"])  # "downloads new codebases" (L3011–3012)
            except Exception as exc:
                poll.errors.append(f"{idea_id}: {exc}")
                continue
            zip_sha = hashlib.sha256(data).hexdigest()
            if zip_sha != meta.get("zip_sha256"):
                self._fail(meta, Status.INFRA_ERROR, "pending zip does not match its recorded sha256")
                poll.errors.append(f"{idea_id}: zip hash mismatch")
                continue
            try:
                env = self.env_for(meta)
                digest = env_digest(env)
            except Exception as exc:
                self._fail(meta, Status.INFRA_ERROR, f"environment unavailable on the scheduler: {exc}")
                poll.errors.append(f"{idea_id}: {exc}")
                continue
            if digest != meta["env"].get("digest"):
                self._fail(meta, Status.INFRA_ERROR, "the environment changed since the idea was implemented")
                poll.errors.append(f"{idea_id}: environment digest mismatch")
                continue
            run_key = make_run_key(zip_sha, digest)
            self.queue.add_submission(idea_id, run_key)
            poll.new_submissions.append(idea_id)
            if self.storage.exists(run_result_path(run_key)):  # executed before (even with another queue)
                self.queue.add_run(run_key, {"run_key": run_key}, status="done")
                poll.reused_runs.append(run_key)
                continue
            job = self.job_for(meta, env, run_key, zip_sha)
            if self.queue.add_run(run_key, job.to_json()):
                poll.new_runs.append(run_key)
                new_jobs.append(job)
            else:
                poll.reused_runs.append(run_key)
        if new_jobs and self.cfg.scheduler.runner != "inprocess":
            poll.dispatched += self._dispatch(new_jobs)
        poll.reconciled += reconcile(self.storage, self.queue)
        return poll

    # ------------------------------------------------------------------ external runners
    def runner(self) -> JobRunner:
        if self._runner is None:
            s = self.cfg.scheduler
            log_dir = self.queue.path.parent / "runner_logs"
            if s.runner == "local":
                self._runner = make_runner("local", log_dir, max_parallel=s.max_parallel)
            elif s.runner == "slurm":
                self._runner = make_runner(
                    "slurm", log_dir, partition=s.slurm_partition, extra_directives=s.slurm_directives
                )
            elif s.runner == "kubernetes":
                if not s.k8s_image:
                    raise ValueError("scheduler.k8s_image is required for the Kubernetes runner")
                self._runner = make_runner(
                    "kubernetes", log_dir, image=s.k8s_image, namespace=s.k8s_namespace
                )
            else:
                raise ValueError("the in-process scheduler has no external runner")
        return self._runner

    def core_job(self, spec: JobSpec) -> Job:
        """The ``csia.core.jobs.Job`` that runs one worker process."""
        python = self.cfg.scheduler.python or sys.executable
        jobs_dir = self.queue.path.parent / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.scheduler.runner == "kubernetes":  # no shared filesystem assumed: pass the job inline
            args: tuple[str, ...] = ("--job-json", json.dumps(spec.to_json()))
        else:
            job_file = jobs_dir / f"{spec.run_key}.json"
            job_file.write_text(json.dumps(spec.to_json(), indent=2), encoding="utf-8")
            args = ("--job", str(job_file))
        r = spec.resources or {}
        return Job(
            name=f"csia-exec-{spec.run_key[:12]}",
            command=(python, "-m", "csia.researcher.executor.worker", *args),
            workdir=str(self.queue.path.parent),
            resources=Resources(  # what the environment asks for (resources.yaml), plus the worker's overhead
                cpus=int(r.get("cpus", 1)),
                gpus=int(r.get("gpus", 0)),
                memory_gb=float(r.get("memory_gb", 4.0)) + 1.0,
                time_limit_s=int(spec.lease_s),
            ),
        )

    def _dispatch(self, jobs: list[JobSpec]) -> list[str]:
        core = [self.core_job(j) for j in jobs]
        results = self.runner().run(core)  # LocalRunner blocks until done; Slurm/K8s return when submitted
        for spec, res in zip(jobs, results, strict=True):
            self.queue.mark_submitted(spec.run_key, res.external_id or res.status.value)
        return [j.run_key for j in jobs]


def schedule_loop(
    storage: Storage | str | Path,
    cfg: ExecutorConfig | None = None,
    *,
    queue: ExecQueue | None = None,
    poll_s: float | None = None,
    max_polls: int | None = None,
    until_idle: bool = False,
    stop: threading.Event | None = None,
) -> int:
    """Scheduler service loop: poll every ``poll_s`` (default ``scheduler.poll_s``).

    Stops when ``stop`` is set, after ``max_polls`` polls, or (``until_idle``) at the first poll with nothing
    new to schedule or reconcile. Returns the number of ideas scheduled.
    """
    cfg = cfg or ExecutorConfig()
    storage = storage if isinstance(storage, Storage) else get_storage(storage)
    queue = queue or ExecQueue(default_queue_path(storage, cfg.queue_path))
    scheduler = Scheduler(storage, queue, cfg)
    interval = cfg.scheduler.poll_s if poll_s is None else poll_s
    scheduled = polls = 0
    while True:
        poll = scheduler.poll_once()
        scheduled += len(poll.new_submissions)
        polls += 1
        if (stop is not None and stop.is_set()) or (max_polls is not None and polls >= max_polls):
            break
        if until_idle and poll.idle:
            break
        time.sleep(interval)
    return scheduled


__all__ = ["SchedulePoll", "Scheduler", "schedule_loop"]
