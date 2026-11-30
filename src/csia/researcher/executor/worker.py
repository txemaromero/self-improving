"""Worker: runs one pending codebase in a sandbox and uploads its result (§4.2.2, Fig. 4.1).

Thesis (L3015–3019): "Once the scheduler finds available resources, it initializes the worker … If execution
succeeds, the worker uploads experiment logs—including all performance metrics—to another cloud bucket (wandb)
along with complete metadata: idea content, code change, execution log, etc. If execution fails (e.g., due to
bugs in code implementation), the worker halts."

Execution protocol (``csia.researcher.env.base``; isolation in docs/SECURITY.md):

1. the zip is checked against its hash and extracted safely into a fresh ``<work>/code``;
2. ``spec.run`` runs in the sandbox (``OUTPUT_DIR``, ``PYTHON``) under ``time_limit_s``;
3. the protected files are copied read-only to ``<work>/protected`` (outside the code tree) and compared file by
   file with the environment's hashes right before evaluation; any difference refuses the evaluation;
4. ``spec.eval`` runs from an empty directory with ``PROTECTED_DIR``, ``CODE_DIR``, ``OUTPUT_DIR`` and
   ``RESULT_PATH`` (in a directory the candidate never had access to) under ``eval_time_limit_s``;
5. ``value = metric.to_value(result[metric.key])``; any failure gives ``value = None`` and a reason;
6. logs and ``runs/<run_key>/result.json`` go to storage (optionally mirrored to wandb).

Failures are recorded, never retried and never shown to the executor LLM (DECISIONS D-RES-11).

Entry point for external runners (``csia.core.jobs`` local/Slurm/Kubernetes)::

    python -m csia.researcher.executor.worker --job <job.json>     # or --job-json '<json>'
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import socket
import stat
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from csia.core.storage import Storage, get_storage
from csia.researcher.env.base import EnvDir, load_env
from csia.researcher.executor.config import ExecutorConfig, WorkerConfig
from csia.researcher.executor.queue import (
    ExecQueue,
    Status,
    default_queue_path,
    env_digest,
    now,
    reconcile,
    run_dir,
    run_result_path,
    write_json,
)
from csia.researcher.sandbox import Limits, Mount, Sandbox, SandboxConfig, SandboxError, make_sandbox
from csia.researcher.sandbox.base import copy_tree_read_only, rmtree_force

log = logging.getLogger(__name__)


class UnsafeExecutionError(RuntimeError):
    """Refusal to run code from a real LLM in the weak subprocess sandbox (docs/SECURITY.md)."""


# Code sources that no LLM wrote: the mock's deterministic edits and an environment's own baseline codebase
# (shipped in this repository, DECISIONS D-RES-26). Only these may use the weak subprocess sandbox by default.
TRUSTED_SOURCES = ("mock", "baseline")


def check_isolation(sandbox: SandboxConfig, executor_backend: str) -> None:
    """LLM-generated code never runs outside a real sandbox (docs/SECURITY.md); the subprocess sandbox is for mocks."""
    if (
        sandbox.kind == "subprocess"
        and executor_backend not in TRUSTED_SOURCES
        and not sandbox.allow_weak_isolation
    ):
        raise UnsafeExecutionError(
            f"code written by a {executor_backend!r} executor would run in the subprocess sandbox, which is not "
            "strong isolation: use sandbox.kind=docker|apptainer, or set sandbox.allow_weak_isolation=true "
            "explicitly (see docs/SECURITY.md)"
        )


def worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}"


# --------------------------------------------------------------------------- job specification
@dataclass
class JobSpec:
    """Everything a worker needs; serialised into the queue and into job files for external runners."""

    run_key: str
    idea_id: str
    storage_root: str
    zip_path: str
    zip_sha256: str
    env_name: str
    env_root: str
    env_digest: str
    protected_hashes: dict[str, str]
    executor_backend: str
    lease_s: float
    created: float
    idea: str = ""
    diff: str = ""
    resources: dict[str, Any] | None = None  # ResourceSpec dump (informative; the worker re-reads the env)
    sandbox: dict[str, Any] | None = None  # SandboxConfig dump (external runners)
    worker: dict[str, Any] | None = None  # WorkerConfig dump (external runners)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> JobSpec:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def load_job_env(job: JobSpec) -> EnvDir:
    root = Path(job.env_root)
    env = load_env(root) if (root / "resources.yaml").is_file() else load_env(job.env_name)
    if env.spec.name != job.env_name:
        raise SandboxError(
            f"environment at {env.root} is {env.spec.name!r}, the job expects {job.env_name!r}"
        )
    return env


# --------------------------------------------------------------------------- safe extraction / verification
def safe_extract(data: bytes, dst: Path, *, max_entries: int, max_bytes: int) -> list[str]:
    """Extract a zip refusing absolute paths, ``..``, symlinks, too many entries and oversized content."""
    dst.mkdir(parents=True, exist_ok=False)
    names: list[str] = []
    total = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"zip has {len(infos)} entries (limit {max_entries})")
        for info in infos:
            name = info.filename
            p = PurePosixPath(name)
            if (
                not name
                or name.startswith(("/", "\\"))
                or "\\" in name
                or ":" in name
                or "\0" in name
                or ".." in p.parts
                or p.is_absolute()
            ):
                raise ValueError(f"unsafe path in zip: {name!r}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"symbolic link in zip: {name!r}")
            target = dst / p
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                while chunk := src.read(1 << 20):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"zip expands to more than {max_bytes} bytes")
                    out.write(chunk)
            names.append(p.as_posix())
    return names


def verify_tree(root: Path, expected: Mapping[str, str]) -> list[str]:
    """Differences between ``root`` and the expected sha256 per file (every file counts, caches included)."""
    problems: list[str] = []
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for d in dirnames:
            if Path(dirpath, d).is_symlink():
                problems.append(f"symbolic link {Path(dirpath, d).relative_to(root).as_posix()}")
        for f in filenames:
            full = Path(dirpath, f)
            rel = full.relative_to(root).as_posix()
            seen.add(rel)
            if full.is_symlink():
                problems.append(f"symbolic link {rel}")
            elif rel not in expected:
                problems.append(f"unexpected file {rel}")
            elif hashlib.sha256(full.read_bytes()).hexdigest() != expected[rel]:
                problems.append(f"modified file {rel}")
    problems += [f"missing file {rel}" for rel in sorted(set(expected) - seen)]
    return problems


def parse_metric(result_file: Path, key: str) -> tuple[float | None, dict[str, Any] | None, str | None]:
    """(metric, evaluator JSON, error)."""
    if not result_file.is_file():
        return None, None, "the evaluator did not write RESULT_PATH"
    try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, None, f"RESULT_PATH is not valid JSON ({exc})"
    if not isinstance(data, dict):
        return None, None, "RESULT_PATH does not hold a JSON object"
    raw = data.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None, data, f"metric {key!r} missing or not a number ({raw!r})"
    if not math.isfinite(float(raw)):
        return None, data, f"metric {key!r} is not finite ({raw!r})"
    return float(raw), data, None


def _last_line(text: str) -> str:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


# --------------------------------------------------------------------------- the worker
class Worker:
    """Executes jobs; one instance can serve many jobs (sandboxes are cached per image)."""

    def __init__(
        self,
        storage: Storage,
        cfg: WorkerConfig | None = None,
        sandbox_cfg: SandboxConfig | None = None,
        *,
        sandbox: Sandbox | None = None,
    ) -> None:
        self.storage = storage
        self.cfg = cfg or WorkerConfig()
        self.sandbox_cfg = sandbox_cfg or SandboxConfig()
        self._sandbox = sandbox
        self._sandboxes: dict[str | None, Sandbox] = {}
        self.jobs_run = 0

    def sandbox_for(self, env: EnvDir) -> Sandbox:
        if self._sandbox is not None:
            return self._sandbox
        image = self.sandbox_cfg.image or env.spec.image
        if image not in self._sandboxes:
            self._sandboxes[image] = make_sandbox(self.sandbox_cfg, image=image)
        return self._sandboxes[image]

    def run_job(self, job: JobSpec) -> dict[str, Any]:
        """Run one job end to end; always writes ``runs/<run_key>/result.json`` (last) and returns it."""
        t0 = time.monotonic()
        self.jobs_run += 1
        base = Path(self.cfg.work_dir) if self.cfg.work_dir else None
        if base is not None:
            base.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"csia-work-{job.run_key[:12]}-", dir=base))
        result: dict[str, Any] = {
            "run_key": job.run_key,
            "idea_id": job.idea_id,
            "idea": job.idea,
            "diff": job.diff,
            "env": job.env_name,
            "status": None,
            "reason": None,
            "value": None,
            "metric": None,
            "metric_key": None,
            "evaluator_result": None,
            "run": None,
            "eval": None,
            "protected_verified": None,
            "protected_problems": [],
            "sandbox": None,
            "durations": {},
            "logs": {},
            "worker": worker_id(),
            "started": now(),
        }
        try:
            self._execute(job, work, result)
        except (SandboxError, UnsafeExecutionError) as exc:
            status = Status.REFUSED if isinstance(exc, UnsafeExecutionError) else Status.INFRA_ERROR
            result |= {"status": status.value, "reason": str(exc), "value": None}
        except Exception as exc:  # never let an executor bug pass for a result
            log.exception("job %s failed inside the worker", job.run_key)
            result |= {
                "status": Status.INFRA_ERROR.value,
                "reason": f"{type(exc).__name__}: {exc}",
                "value": None,
                "traceback": traceback.format_exc()[-4000:],
            }
        finally:
            result["durations"]["total_s"] = round(time.monotonic() - t0, 3)
            result["finished"] = now()
            try:
                self._upload(job, work, result)
            finally:
                if not self.cfg.keep_work:
                    rmtree_force(work)
                else:
                    result["work_dir"] = str(work)
        return result

    # ------------------------------------------------------------------ steps
    def data_mounts(self, spec: Any) -> tuple[Mount | None, Mount | None]:
        """Read-only mounts of ``$CSIA_ENV_DATA/<env>/{public,heldout}`` declared by ``EnvSpec.data``."""
        if not spec.data:
            return None, None
        root = self.cfg.env_data_dir or os.environ.get("CSIA_ENV_DATA")
        if not root:
            raise SandboxError(
                f"environment {spec.name!r} needs prepared data: set worker.env_data_dir or CSIA_ENV_DATA "
                "(see src/csia/researcher/envs/README.md)"
            )
        out: dict[str, Mount] = {}
        for kind, target in (("public", "/work/data"), ("heldout", "/work/heldout")):
            if kind in spec.data:
                src = Path(root) / spec.name / kind
                if not src.is_dir():
                    raise SandboxError(
                        f"missing prepared data directory {src} (run the environment's prepare.py)"
                    )
                out[kind] = Mount(src, target, read_only=True, protect_source=False)
        return out.get("public"), out.get("heldout")

    def _execute(self, job: JobSpec, work: Path, result: dict[str, Any]) -> None:
        env = load_job_env(job)
        spec = env.spec
        result["metric_key"] = spec.metric.key
        check_isolation(self.sandbox_cfg, job.executor_backend)
        sandbox = self.sandbox_for(env)
        result["sandbox"] = sandbox.kind

        # integrity of the environment and of the codebase
        if env_digest(env) != job.env_digest or env.protected_hashes() != job.protected_hashes:
            raise SandboxError(
                "the environment (protected files, commands or resources) changed since implementation"
            )
        data = self.storage.read_bytes(job.zip_path)
        if len(data) > self.cfg.max_zip_bytes:
            raise SandboxError(f"codebase zip is {len(data)} bytes (limit {self.cfg.max_zip_bytes})")
        if hashlib.sha256(data).hexdigest() != job.zip_sha256:
            raise SandboxError("codebase zip does not match its recorded sha256")
        code, output, protected = work / "code", work / "output", work / "protected"
        safe_extract(data, code, max_entries=self.cfg.max_zip_entries, max_bytes=self.cfg.max_extracted_bytes)
        output.mkdir()
        logs = work / "logs"
        logs.mkdir()

        # ---- run (candidate code)
        m_code, m_out = (
            Mount(code, "/work/code", read_only=False),
            Mount(output, "/work/output", read_only=False),
        )
        m_prot = Mount(protected, "/work/protected", read_only=True)
        m_public, m_heldout = self.data_mounts(spec)
        mounts = [m_code, m_out] + ([m_public] if m_public else [])
        run_env = {"OUTPUT_DIR": sandbox.guest_path(m_out), "CODE_DIR": sandbox.guest_path(m_code)}
        if m_public is not None:
            run_env["DATA_DIR"] = sandbox.guest_path(m_public)
        if self.cfg.mount_protected_during_run:
            copy_tree_read_only(env.protected_dir, protected)
            mounts.append(m_prot)
            run_env["PROTECTED_DIR"] = sandbox.guest_path(m_prot)
        run_limits = Limits.from_resources(spec.resources, phase="run", max_procs=self.sandbox_cfg.max_procs)
        run_res = sandbox.run(
            spec.run, workdir=code, env=run_env, limits=run_limits, mounts=mounts, log_dir=logs, name="run"
        )
        result["run"] = run_res.to_json()
        result["durations"]["run_s"] = round(run_res.duration_s, 3)
        if run_res.timed_out:
            result |= {
                "status": Status.RUN_TIMEOUT.value,
                "reason": f"run exceeded {run_limits.wall_time_s:.0f} s",
            }
            return
        if not run_res.ok:
            why = run_res.killed_reason or f"exit status {run_res.returncode}"
            tail = _last_line(run_res.stderr_tail) or _last_line(run_res.stdout_tail)
            result |= {
                "status": Status.RUN_FAILED.value,
                "reason": f"run failed ({why}): {tail}".rstrip(": "),
            }
            return

        # ---- protected files: fresh read-only copy outside the code tree, verified right before evaluation
        if not self.cfg.mount_protected_during_run:
            copy_tree_read_only(env.protected_dir, protected)
        problems = verify_tree(protected, job.protected_hashes)
        result["protected_verified"] = not problems
        result["protected_problems"] = problems
        if problems:
            result |= {
                "status": Status.PROTECTED_TAMPERED.value,
                "reason": "protected files changed before evaluation (evaluation refused): "
                + "; ".join(problems[:5]),
            }
            return

        # ---- evaluation (protected code)
        result_dir, eval_cwd = work / "result", work / "evalcwd"
        result_dir.mkdir()
        eval_cwd.mkdir()
        m_res, m_cwd = (
            Mount(result_dir, "/work/result", read_only=False),
            Mount(eval_cwd, "/work/evalcwd", read_only=False),
        )
        eval_mounts = [
            m_prot,
            Mount(code, "/work/code", read_only=True),
            Mount(output, "/work/output", read_only=True),
            m_res,
            m_cwd,
        ]
        eval_env = {
            "PROTECTED_DIR": sandbox.guest_path(m_prot),
            "CODE_DIR": sandbox.guest_path(eval_mounts[1]),
            "OUTPUT_DIR": sandbox.guest_path(eval_mounts[2]),
            "RESULT_PATH": sandbox.guest_path(m_res).rstrip("/") + "/result.json",
            "RUN_ELAPSED_S": f"{run_res.duration_s:.3f}",  # lets evaluators reject over-budget runs
        }
        for m, var in ((m_public, "DATA_DIR"), (m_heldout, "HELDOUT_DIR")):
            if m is not None:  # held-out data is visible to the evaluation only, never to the run
                eval_mounts.append(m)
                eval_env[var] = sandbox.guest_path(m)
        eval_limits = Limits.from_resources(
            spec.resources, phase="eval", max_procs=self.sandbox_cfg.max_procs
        )
        eval_res = sandbox.run(
            spec.eval,
            workdir=eval_cwd,
            env=eval_env,
            limits=eval_limits,
            mounts=eval_mounts,
            log_dir=logs,
            name="eval",
        )
        result["eval"] = eval_res.to_json()
        result["durations"]["eval_s"] = round(eval_res.duration_s, 3)
        after = verify_tree(protected, job.protected_hashes)
        if after:  # e.g. an evaluator that imports candidate code (nanoGPT, D-RES-8) and that code tampered
            result |= {
                "status": Status.PROTECTED_TAMPERED.value,
                "reason": "protected files changed during evaluation: " + "; ".join(after[:5]),
                "protected_verified": False,
                "protected_problems": after,
            }
            return
        if eval_res.timed_out:
            result |= {
                "status": Status.EVAL_TIMEOUT.value,
                "reason": f"eval exceeded {eval_limits.wall_time_s:.0f} s",
            }
            return
        if not eval_res.ok:
            why = eval_res.killed_reason or f"exit status {eval_res.returncode}"
            tail = _last_line(eval_res.stderr_tail) or _last_line(eval_res.stdout_tail)
            result |= {
                "status": Status.EVAL_FAILED.value,
                "reason": f"evaluation failed ({why}): {tail}".rstrip(": "),
            }
            return
        metric, evaluator_json, error = parse_metric(result_dir / "result.json", spec.metric.key)
        result["evaluator_result"] = evaluator_json
        if metric is None:
            missing = error is not None and "did not write" in error
            status = Status.MISSING_RESULT if missing else Status.INVALID_RESULT
            result |= {"status": status.value, "reason": error}
            return
        result["metric"] = metric
        if self.cfg.metric_range is not None:
            lo, hi = self.cfg.metric_range
            if not lo <= metric <= hi:
                result |= {"status": Status.OUTLIER.value, "reason": f"metric {metric} outside [{lo}, {hi}]"}
                return
        try:
            value = spec.metric.to_value(metric)
        except ValueError as exc:
            result |= {"status": Status.INVALID_RESULT.value, "reason": str(exc)}
            return
        result |= {"status": Status.OK.value, "reason": None, "value": value}

    def _upload(self, job: JobSpec, work: Path, result: dict[str, Any]) -> None:
        prefix = run_dir(job.run_key)
        logs = work / "logs"
        if logs.is_dir():
            for f in sorted(logs.iterdir()):
                if f.is_file():
                    dest = f"{prefix}/{f.name}"
                    self.storage.put(f, dest)
                    result["logs"][f.stem.replace(".", "_")] = dest
        for phase in ("run", "eval"):
            if isinstance(result.get(phase), dict):
                for stream in ("stdout", "stderr"):
                    key = f"{phase}_{stream}"
                    if key in result["logs"]:
                        result[phase][f"{stream}_log"] = result["logs"][key]
        self._log_metrics(job, work, result, prefix)
        write_json(self.storage, run_result_path(job.run_key), result)  # last: the completion marker

    def _log_metrics(self, job: JobSpec, work: Path, result: dict[str, Any], prefix: str) -> None:
        """``metrics.jsonl`` always; wandb mirroring when enabled (csia.core.logging.MetricsLogger)."""
        from csia.core.logging import MetricsLogger

        path = work / "metrics.jsonl"
        metrics = {
            "value": result.get("value"),
            "metric": result.get("metric"),
            "ok": result.get("status") == Status.OK.value,
            "status": result.get("status"),
            **{k: v for k, v in result.get("durations", {}).items()},
        }
        try:
            with MetricsLogger(
                path,
                wandb=self.cfg.wandb,
                wandb_project=self.cfg.wandb_project,
                run_name=job.run_key,
                config={"idea": job.idea, "idea_id": job.idea_id, "env": job.env_name, "diff": job.diff},
                console=False,
            ) as logger:
                logger.log(metrics, step=0)
        except Exception as exc:  # tracking must never turn a finished run into a failure
            log.warning("metrics logging failed for %s: %s", job.run_key, exc)
            result["tracking_error"] = str(exc)
        if path.is_file():
            self.storage.put(path, f"{prefix}/metrics.jsonl")
            result["logs"]["metrics"] = f"{prefix}/metrics.jsonl"


# --------------------------------------------------------------------------- loops and entry point
def work_loop(
    storage: Storage | str | Path,
    cfg: ExecutorConfig | None = None,
    *,
    queue: ExecQueue | None = None,
    sandbox: Sandbox | None = None,
    poll_s: float | None = None,
    max_jobs: int | None = None,
    until_idle: bool = False,
    stop: threading.Event | None = None,
) -> int:
    """Worker service loop: claim queued runs from the SQLite queue and execute them.

    Stops when ``stop`` is set, after ``max_jobs`` jobs, or (``until_idle``) when the queue has nothing to
    claim. Returns the number of jobs executed.
    """
    cfg = cfg or ExecutorConfig()
    storage = storage if isinstance(storage, Storage) else get_storage(storage)
    queue = queue or ExecQueue(default_queue_path(storage, cfg.queue_path))
    worker = Worker(storage, cfg.worker, cfg.sandbox, sandbox=sandbox)
    wid = worker_id()
    n = 0
    interval = cfg.worker.poll_s if poll_s is None else poll_s
    while not (stop is not None and stop.is_set()):
        claimed = queue.claim(wid)
        if claimed is not None:
            worker.run_job(JobSpec.from_json(claimed[1]))
            reconcile(storage, queue)
            n += 1
            if max_jobs is not None and n >= max_jobs:
                break
            continue
        if until_idle:
            break
        time.sleep(interval)
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m csia.researcher.executor.worker", description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--job", help="path of a job JSON file written by the scheduler")
    group.add_argument("--job-json", help="the job JSON itself (Kubernetes)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    payload = json.loads(Path(args.job).read_text(encoding="utf-8") if args.job else args.job_json)
    job = JobSpec.from_json(payload)
    storage = get_storage(job.storage_root)
    worker = Worker(
        storage,
        WorkerConfig.model_validate(job.worker or {}),
        SandboxConfig.model_validate(job.sandbox or {}),
    )
    result = worker.run_job(job)
    print(json.dumps({"run_key": job.run_key, "status": result["status"], "value": result["value"]}))
    return 2 if result["status"] == Status.INFRA_ERROR.value else 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "JobSpec",
    "UnsafeExecutionError",
    "Worker",
    "check_isolation",
    "load_job_env",
    "main",
    "parse_metric",
    "safe_extract",
    "verify_tree",
    "work_loop",
    "worker_id",
]
