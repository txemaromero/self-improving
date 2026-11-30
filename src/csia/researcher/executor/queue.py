"""Execution queue between the Implementer, the Scheduler and the Worker (Fig. 4.1, §4.2.2).

The thesis' services talk through cloud buckets: "the patched codebase is submitted to a cloud bucket as a .zip
file" (L3009), the scheduler "downloads new codebases from the cloud" (L3011–3012) and the worker "uploads
experiment logs … to another cloud bucket" (L3016–3017). Here the buckets are prefixes of a
:class:`csia.core.storage.Storage` root and the bookkeeping (what has been scheduled, claimed, finished) is a
small SQLite database, so the three services can run in one process (``smoke``) or as separate loops::

    ideas/<idea_id>.json              submitted ideas (distributed mode; the ideator's outbox)
    pending/<idea_id>.zip             patched codebase (deterministic zip)
    pending/<idea_id>.json            metadata: idea, diff, executor model, every attempt; written last (commit)
    runs/<run_key>/result.json        one execution: status, value, metric, durations, sandbox results
    runs/<run_key>/*.log              full stdout/stderr of run.sh and eval.sh
    results/<idea_id>.json            final record of an idea (also for implementation failures)

``run_key`` is a content hash of the zip and of the environment (protected files + commands + resources), so
the same codebase submitted twice runs once (scheduler idempotency, L3012–3013).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from csia.core.storage import Storage
from csia.researcher.env.base import EnvDir, tree_digest

IDEAS, PENDING, RESULTS, RUNS = "ideas", "pending", "results", "runs"


def idea_path(idea_id: str) -> str:
    return f"{IDEAS}/{idea_id}.json"


def pending_zip_path(idea_id: str) -> str:
    return f"{PENDING}/{idea_id}.zip"


def pending_meta_path(idea_id: str) -> str:
    return f"{PENDING}/{idea_id}.json"


def result_path(idea_id: str) -> str:
    return f"{RESULTS}/{idea_id}.json"


def run_dir(run_key: str) -> str:
    return f"{RUNS}/{run_key}"


def run_result_path(run_key: str) -> str:
    return f"{RUNS}/{run_key}/result.json"


def make_idea_id(env_name: str, idea: str) -> str:
    """Deterministic id: resubmitting the same idea on the same environment reuses its record (resume)."""
    return hashlib.sha256(f"{env_name}\0{idea}".encode()).hexdigest()[:16]


def env_digest(env: EnvDir) -> str:
    """Everything outside the candidate's code that determines its result."""
    s = env.spec
    payload = {
        "name": s.name,
        "protected": tree_digest(env.protected_hashes()),
        "run": s.run,
        "eval": s.eval,
        "metric": s.metric.model_dump(),
        "resources": s.resources.model_dump(),
        "image": s.image,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def make_run_key(zip_sha256: str, digest: str) -> str:
    return hashlib.sha256(f"{zip_sha256}\0{digest}".encode()).hexdigest()[:24]


def now() -> float:
    return round(time.time(), 3)


def read_json(storage: Storage, path: str) -> dict[str, Any]:
    data = json.loads(storage.read_text(path))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def write_json(storage: Storage, path: str, data: dict[str, Any]) -> None:
    storage.write_text(path, json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")


# --------------------------------------------------------------------------- records
class Status(StrEnum):
    OK = "ok"
    IMPLEMENTATION_FAILED = "implementation_failed"  # no sample produced an applicable diff
    RUN_FAILED = "run_failed"  # run.sh exited non-zero (e.g. a bug in the implementation, L3019)
    RUN_TIMEOUT = "run_timeout"
    EVAL_FAILED = "eval_failed"
    EVAL_TIMEOUT = "eval_timeout"
    MISSING_RESULT = "missing_result"
    INVALID_RESULT = "invalid_result"
    PROTECTED_TAMPERED = "protected_tampered"  # protected files changed before evaluation: eval refused
    OUTLIER = "outlier"  # metric outside the configured plausibility range
    REFUSED = "refused"  # policy refusal (e.g. weak sandbox for real-LLM code)
    INFRA_ERROR = "infra_error"  # the executor itself failed (not the candidate's fault)
    PENDING = "pending"  # not finished when the caller stopped waiting


@dataclass
class RunRecord:
    """What ``value_batch`` returns per idea; ``raw`` is the full ``results/<idea_id>.json``."""

    idea: str
    idea_id: str
    value: float | None
    metric: float | None
    status: str
    reason: str | None
    diff: str | None
    run_key: str | None = None
    chosen_sample: int | None = None
    env: str = ""
    paths: dict[str, str] = field(default_factory=dict)
    durations: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return self.value is not None

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> RunRecord:
        return cls(
            idea=d["idea"],
            idea_id=d["idea_id"],
            value=d.get("value"),
            metric=d.get("metric"),
            status=d["status"],
            reason=d.get("reason"),
            diff=d.get("diff"),
            run_key=d.get("run_key"),
            chosen_sample=d.get("chosen_sample"),
            env=d.get("env", ""),
            paths=dict(d.get("paths") or {}),
            durations=dict(d.get("durations") or {}),
            raw=d,
        )

    @classmethod
    def pending(cls, idea: str, idea_id: str, env: str = "") -> RunRecord:
        return cls(idea, idea_id, None, None, Status.PENDING.value, "not finished", None, env=env)


def build_record(meta: dict[str, Any], run: dict[str, Any] | None, **overrides: Any) -> dict[str, Any]:
    """``results/<idea_id>.json`` from the pending metadata and (if it ran) the execution result."""
    idea_id = meta["idea_id"]
    paths = {"result": result_path(idea_id)}
    if meta.get("zip_path"):
        paths |= {"pending_zip": meta["zip_path"], "pending_meta": pending_meta_path(idea_id)}
    record: dict[str, Any] = {
        "idea_id": idea_id,
        "idea": meta["idea"],
        "env": meta.get("env", {}).get("name", ""),
        "status": None,
        "reason": None,
        "value": None,
        "metric": None,
        "metric_key": None,
        "diff": meta.get("diff"),
        "chosen_sample": meta.get("chosen_sample"),
        "run_key": meta.get("run_key"),
        "executor": meta.get("executor"),
        "implementation": {
            "n_samples": meta.get("n_samples"),
            "max_revisions": meta.get("max_revisions"),
            "samples": meta.get("samples", []),
            "warnings": meta.get("warnings", []),
        },
        "execution": None,
        "paths": paths,
        "durations": {},
        "created": meta.get("created"),
        "finished": now(),
    }
    if run is not None:
        record |= {k: run.get(k) for k in ("status", "reason", "value", "metric", "metric_key", "run_key")}
        record["execution"] = {k: v for k, v in run.items() if k not in ("idea", "diff")}
        record["durations"] = dict(run.get("durations") or {})
        record["paths"] |= dict(run.get("logs") or {}) | {"run_result": run_result_path(run["run_key"])}
    record |= overrides
    return record


# --------------------------------------------------------------------------- SQLite queue
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_key TEXT PRIMARY KEY,
    status TEXT NOT NULL,              -- queued | running | submitted | done
    job TEXT NOT NULL,                 -- JSON job specification (see worker.JobSpec)
    created REAL NOT NULL,
    updated REAL NOT NULL,
    lease_until REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    worker TEXT,
    external_id TEXT
);
CREATE TABLE IF NOT EXISTS submissions (
    idea_id TEXT PRIMARY KEY,
    run_key TEXT NOT NULL,
    status TEXT NOT NULL,              -- waiting | done
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS submissions_by_run ON submissions(run_key);
"""


class ExecQueue:
    """SQLite bookkeeping shared by the scheduler and the workers (one connection per call: thread-safe)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                c.execute("ROLLBACK")
                raise
            c.execute("COMMIT")

    # ------------------------------------------------------------------ submissions
    def add_submission(self, idea_id: str, run_key: str) -> bool:
        with self._tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO submissions VALUES (?, ?, 'waiting', ?, ?)",
                (idea_id, run_key, now(), now()),
            )
            return cur.rowcount == 1

    def has_submission(self, idea_id: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM submissions WHERE idea_id = ?", (idea_id,)).fetchone() is not None

    def waiting_submissions(self) -> list[tuple[str, str]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT idea_id, run_key FROM submissions WHERE status = 'waiting' ORDER BY created"
            )
            return [(r[0], r[1]) for r in rows]

    def mark_submission_done(self, idea_id: str) -> None:
        with self._tx() as c:
            c.execute(
                "UPDATE submissions SET status = 'done', updated = ? WHERE idea_id = ?", (now(), idea_id)
            )

    def take_submission(self, idea_id: str) -> bool:
        """Atomically move a waiting submission to done; ``True`` for the single caller that succeeds."""
        with self._tx() as c:
            cur = c.execute(
                "UPDATE submissions SET status = 'done', updated = ? WHERE idea_id = ? AND status = 'waiting'",
                (now(), idea_id),
            )
            return cur.rowcount == 1

    def release_submission(self, idea_id: str) -> None:
        with self._tx() as c:
            c.execute(
                "UPDATE submissions SET status = 'waiting', updated = ? WHERE idea_id = ?", (now(), idea_id)
            )

    def submissions_of(self, run_key: str) -> list[str]:
        with self._conn() as c:
            rows = c.execute("SELECT idea_id FROM submissions WHERE run_key = ? ORDER BY created", (run_key,))
            return [r[0] for r in rows]

    # ------------------------------------------------------------------ runs
    def add_run(self, run_key: str, job: dict[str, Any], *, status: str = "queued") -> bool:
        """Insert a run; ``False`` if it already exists (idempotency by content hash)."""
        with self._tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO runs (run_key, status, job, created, updated) VALUES (?, ?, ?, ?, ?)",
                (run_key, status, json.dumps(job), now(), now()),
            )
            return cur.rowcount == 1

    def run_status(self, run_key: str) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT status FROM runs WHERE run_key = ?", (run_key,)).fetchone()
            return None if row is None else str(row[0])

    def get_job(self, run_key: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT job FROM runs WHERE run_key = ?", (run_key,)).fetchone()
            return None if row is None else dict(json.loads(row[0]))

    def claim(self, worker_id: str, *, default_lease_s: float = 7200.0) -> tuple[str, dict[str, Any]] | None:
        """Atomically take the oldest queued run (or one whose worker's lease expired)."""
        t = now()
        with self._tx() as c:
            row = c.execute(
                "SELECT run_key, job FROM runs WHERE status = 'queued' "
                "OR (status = 'running' AND lease_until < ?) ORDER BY created LIMIT 1",
                (t,),
            ).fetchone()
            if row is None:
                return None
            job = dict(json.loads(row[1]))
            lease = float(job.get("lease_s", default_lease_s))
            c.execute(
                "UPDATE runs SET status = 'running', worker = ?, lease_until = ?, attempts = attempts + 1, "
                "updated = ? WHERE run_key = ?",
                (worker_id, t + lease, t, row[0]),
            )
            return str(row[0]), job

    def mark_submitted(self, run_key: str, external_id: str | None) -> None:
        with self._tx() as c:
            c.execute(
                "UPDATE runs SET status = 'submitted', external_id = ?, updated = ? WHERE run_key = ? "
                "AND status != 'done'",
                (external_id, now(), run_key),
            )

    def mark_done(self, run_key: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE runs SET status = 'done', updated = ? WHERE run_key = ?", (now(), run_key))

    def open_runs(self) -> list[str]:
        with self._conn() as c:
            return [
                r[0] for r in c.execute("SELECT run_key FROM runs WHERE status != 'done' ORDER BY created")
            ]

    def counts(self) -> dict[str, int]:
        with self._conn() as c:
            runs = dict(c.execute("SELECT status, COUNT(*) FROM runs GROUP BY status").fetchall())
            subs = dict(c.execute("SELECT status, COUNT(*) FROM submissions GROUP BY status").fetchall())
        return {
            **{f"runs_{k}": int(v) for k, v in runs.items()},
            **{f"ideas_{k}": int(v) for k, v in subs.items()},
        }

    def attempts(self, run_key: str) -> int:
        with self._conn() as c:
            row = c.execute("SELECT attempts FROM runs WHERE run_key = ?", (run_key,)).fetchone()
            return 0 if row is None else int(row[0])


_RECONCILE_LOCK = threading.Lock()


def reconcile(storage: Storage, queue: ExecQueue) -> int:
    """Mark runs whose result reached storage as done and write ``results/<idea_id>.json`` for their ideas.

    Workers started by external runners (local processes, Slurm, Kubernetes) only write to storage; this is how
    their results reach the queue. Each idea record is written by exactly one caller: a lock serialises threads
    and :meth:`ExecQueue.take_submission` arbitrates between processes. Returns the number of records written.
    """
    with _RECONCILE_LOCK:
        for run_key in queue.open_runs():
            if storage.exists(run_result_path(run_key)):
                queue.mark_done(run_key)
        written = 0
        for idea_id, run_key in queue.waiting_submissions():
            if queue.run_status(run_key) != "done" or not storage.exists(run_result_path(run_key)):
                continue
            if not queue.take_submission(idea_id):
                continue  # another process is writing this record
            try:
                if not storage.exists(result_path(idea_id)):
                    meta = read_json(storage, pending_meta_path(idea_id))
                    meta["run_key"] = run_key
                    record = build_record(meta, read_json(storage, run_result_path(run_key)))
                    write_json(storage, result_path(idea_id), record)
                    written += 1
            except BaseException:
                queue.release_submission(idea_id)
                raise
        return written


def default_queue_path(storage: Storage, queue_path: str | None) -> Path:
    if queue_path:
        return Path(queue_path)
    from csia.core.storage import LocalStorage

    if isinstance(storage, LocalStorage):
        return storage.base / "queue" / "queue.sqlite"
    raise ValueError("executor.queue_path is required when the storage root is remote (SQLite must be local)")


__all__ = [
    "IDEAS",
    "PENDING",
    "RESULTS",
    "RUNS",
    "ExecQueue",
    "RunRecord",
    "Status",
    "build_record",
    "default_queue_path",
    "env_digest",
    "idea_path",
    "make_idea_id",
    "make_run_key",
    "pending_meta_path",
    "pending_zip_path",
    "read_json",
    "reconcile",
    "result_path",
    "run_dir",
    "run_result_path",
    "write_json",
]
