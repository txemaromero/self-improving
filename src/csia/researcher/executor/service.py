"""The automated idea executor: Implementer → execution queue → Scheduler → Worker (§4.2.2, Fig. 4.1).

"The automated idea executor implements the value method of Figure 4.2: given a batch of natural-language
ideas, it returns the benchmark performance of each" (L2995–2996). :meth:`Executor.value_batch` wires the
three services in one process (``smoke``, tests): ideas are implemented concurrently and each codebase is
scheduled and executed as soon as it lands in ``pending/`` (pipelined), until every idea has a record in
``results/``. In distributed mode the same services run as separate loops sharing the storage root and the
SQLite queue (:func:`implement_loop`, :func:`schedule_loop`, :func:`work_loop`); the ideator then uses
:func:`submit_ideas` and :func:`collect_results` ("the ideator model can then download execution results and
observe the performance of all submitted ideas with full training logs", L3020–3021).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from csia.core.llm import LLMClient
from csia.core.storage import Storage, get_storage
from csia.researcher.env.base import EnvDir
from csia.researcher.executor.config import ExecutorConfig
from csia.researcher.executor.implementer import Implementation, Implementer, implement_loop, submit_ideas
from csia.researcher.executor.queue import (
    ExecQueue,
    RunRecord,
    default_queue_path,
    make_idea_id,
    read_json,
    reconcile,
    result_path,
)
from csia.researcher.executor.scheduler import Scheduler, schedule_loop
from csia.researcher.executor.worker import (
    JobSpec,
    UnsafeExecutionError,
    Worker,
    check_isolation,
    work_loop,
    worker_id,
)
from csia.researcher.sandbox import Sandbox


def load_record(storage: Storage, idea_id: str) -> RunRecord | None:
    if not storage.exists(result_path(idea_id)):
        return None
    return RunRecord.from_json(read_json(storage, result_path(idea_id)))


async def collect_results(
    storage: Storage,
    idea_ids: Sequence[str],
    *,
    timeout_s: float | None = None,
    poll_s: float = 5.0,
) -> list[RunRecord | None]:
    """Wait until every idea has a result (or ``timeout_s`` passes); missing ones are ``None``."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        records = [load_record(storage, i) for i in idea_ids]
        if all(r is not None for r in records) or (deadline is not None and time.monotonic() >= deadline):
            return records
        await asyncio.sleep(poll_s)


class Executor:
    """In-process executor; ``value_batch`` is what :class:`csia.researcher.env.ai_env.AIResearchEnv` calls."""

    def __init__(
        self,
        env: EnvDir,
        client: LLMClient,
        storage_root: str | Path | Storage,
        cfg: ExecutorConfig | None = None,
        *,
        sandbox: Sandbox | None = None,
        queue: ExecQueue | None = None,
    ) -> None:
        self.env = env
        self.client = client
        self.cfg = cfg or ExecutorConfig()
        # Fail fast: code from a real LLM never runs in the weak subprocess sandbox unless explicitly allowed.
        check_isolation(self.cfg.sandbox, client.config.backend)
        self.storage = storage_root if isinstance(storage_root, Storage) else get_storage(storage_root)
        self.queue = queue or ExecQueue(default_queue_path(self.storage, self.cfg.queue_path))
        self.implementer = Implementer(env, client, self.storage, self.cfg.implementer)
        self.scheduler = Scheduler(self.storage, self.queue, self.cfg)
        self.worker = Worker(self.storage, self.cfg.worker, self.cfg.sandbox, sandbox=sandbox)
        self.worker_id = worker_id()

    def idea_id(self, idea: str) -> str:
        return make_idea_id(self.env.spec.name, idea)

    def record(self, idea_id: str) -> RunRecord | None:
        return load_record(self.storage, idea_id)

    # ------------------------------------------------------------------ in-process pipeline
    def _work(self, claimed: tuple[str, dict[str, object]]) -> None:
        self.worker.run_job(JobSpec.from_json(claimed[1]))
        reconcile(self.storage, self.queue)

    async def _drive(self, impl_tasks: Sequence[asyncio.Task[Implementation]], ids: set[str]) -> None:
        inprocess = self.cfg.scheduler.runner == "inprocess"
        tick = 0.05 if inprocess else max(0.05, self.cfg.scheduler.poll_s)
        deadline = (
            None if self.cfg.collect_timeout_s is None else time.monotonic() + self.cfg.collect_timeout_s
        )
        running: set[asyncio.Future[None]] = set()
        while True:
            for t in impl_tasks:
                exc = t.exception() if t.done() else None
                if exc is not None:
                    raise exc  # e.g. BudgetExceeded: stop the batch
            impl_done = all(
                t.done() for t in impl_tasks
            )  # before the poll, which may let more of them finish
            poll = await asyncio.to_thread(self.scheduler.poll_once)
            if inprocess:
                while len(running) < self.cfg.scheduler.max_parallel:
                    claimed = self.queue.claim(self.worker_id)
                    if claimed is None:
                        break
                    running.add(asyncio.ensure_future(asyncio.to_thread(self._work, claimed)))
            for f in [f for f in running if f.done()]:
                running.discard(f)
                f.result()  # the worker records candidate failures itself; this only re-raises executor bugs
            finished = all(self.storage.exists(result_path(i)) for i in ids)
            if impl_done and finished and not running:
                return
            # Safety net: nothing left to do anywhere but some idea has no record (should not happen).
            stalled = (
                impl_done
                and inprocess
                and not running
                and poll.idle
                and not self.queue.open_runs()
                and not self.queue.waiting_submissions()
            )
            if stalled or (deadline is not None and time.monotonic() >= deadline):
                return
            waitables: set[asyncio.Future[Any]] = set(running)
            waitables.update(t for t in impl_tasks if not t.done())
            if waitables:
                await asyncio.wait(waitables, timeout=tick, return_when=asyncio.FIRST_COMPLETED)
            else:
                await asyncio.sleep(tick)

    async def value_batch(self, ideas: Sequence[str]) -> list[RunRecord]:
        """Implement, schedule and execute a batch of ideas; one :class:`RunRecord` per idea, in order.

        Ideas that already have a record (same environment and text) are not redone, so an interrupted batch
        resumes where it stopped.
        """
        ids = [self.idea_id(i) for i in ideas]
        unique = dict(zip(ids, ideas, strict=True))
        sem = asyncio.Semaphore(self.cfg.implementer.max_concurrent_ideas)

        async def implement(iid: str, idea: str) -> Implementation:
            async with sem:
                return await self.implementer.implement(idea, idea_id=iid)

        tasks = [asyncio.create_task(implement(iid, idea)) for iid, idea in unique.items()]
        try:
            await self._drive(tasks, set(unique))
        except BaseException:
            for t in tasks:
                t.cancel()
            raise
        out = []
        for iid, idea in zip(ids, ideas, strict=True):
            rec = self.record(iid)
            out.append(rec if rec is not None else RunRecord.pending(idea, iid, self.env.spec.name))
        return out

    async def execute_diff(self, diff: str, *, idea: str = "", source: str = "external") -> RunRecord:
        """Fig. 4.2 (right) ``value(code_diff)``: validate, patch, run and evaluate a given diff (no LLM).

        ``source`` is recorded as the executor backend and enters the isolation policy (only ``"mock"`` may use the
        subprocess sandbox without ``allow_weak_isolation``).
        """
        check_isolation(self.cfg.sandbox, source)
        impl = await asyncio.to_thread(self.implementer.submit_diff, diff, idea=idea, source=source)
        await self._drive([], {impl.idea_id})
        rec = self.record(impl.idea_id)
        return rec if rec is not None else RunRecord.pending(idea, impl.idea_id, self.env.spec.name)

    async def execute_baseline(self) -> RunRecord:
        """Run and evaluate the unmodified codebase (β of Algorithm 1, the baselines of Table 4.1; D-RES-26)."""
        check_isolation(self.cfg.sandbox, "baseline")
        impl = await asyncio.to_thread(self.implementer.submit_baseline)
        await self._drive([], {impl.idea_id})
        rec = self.record(impl.idea_id)
        return rec if rec is not None else RunRecord.pending(impl.idea, impl.idea_id, self.env.spec.name)

    # ------------------------------------------------------------------ distributed mode helpers
    def submit(self, ideas: Sequence[str]) -> list[str]:
        """Distributed mode: put ideas in the inbox for :func:`implement_loop`; returns their ids."""
        return submit_ideas(self.storage, self.env.spec.name, ideas)

    async def collect(
        self, idea_ids: Sequence[str], *, timeout_s: float | None = None, poll_s: float = 5.0
    ) -> list[RunRecord | None]:
        return await collect_results(self.storage, idea_ids, timeout_s=timeout_s, poll_s=poll_s)


__all__ = [
    "Executor",
    "UnsafeExecutionError",
    "collect_results",
    "implement_loop",
    "load_record",
    "schedule_loop",
    "submit_ideas",
    "work_loop",
]
