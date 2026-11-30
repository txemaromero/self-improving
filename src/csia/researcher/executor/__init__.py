"""Automated idea executor (§4.2.2, Fig. 4.1): Implementer → execution queue → Scheduler → Worker."""

from csia.researcher.executor.config import ExecutorConfig, ImplementerConfig, SchedulerConfig, WorkerConfig
from csia.researcher.executor.diffs import (
    DiffError,
    DiffValidation,
    ParsedDiff,
    PatchResult,
    apply_diff,
    extract_diff,
    parse_diff,
    validate_diff,
)
from csia.researcher.executor.implementer import TAG_IMPLEMENT, TAG_REVISE, Implementation, Implementer
from csia.researcher.executor.queue import ExecQueue, RunRecord, Status, make_idea_id
from csia.researcher.executor.scheduler import SchedulePoll, Scheduler
from csia.researcher.executor.service import (
    Executor,
    collect_results,
    implement_loop,
    load_record,
    schedule_loop,
    submit_ideas,
    work_loop,
)
from csia.researcher.executor.worker import JobSpec, UnsafeExecutionError, Worker, check_isolation

__all__ = [
    "TAG_IMPLEMENT",
    "TAG_REVISE",
    "DiffError",
    "DiffValidation",
    "ExecQueue",
    "Executor",
    "ExecutorConfig",
    "Implementation",
    "Implementer",
    "ImplementerConfig",
    "JobSpec",
    "ParsedDiff",
    "PatchResult",
    "RunRecord",
    "SchedulePoll",
    "Scheduler",
    "SchedulerConfig",
    "Status",
    "UnsafeExecutionError",
    "Worker",
    "WorkerConfig",
    "apply_diff",
    "check_isolation",
    "collect_results",
    "extract_diff",
    "implement_loop",
    "load_record",
    "make_idea_id",
    "parse_diff",
    "schedule_loop",
    "submit_ideas",
    "validate_diff",
    "work_loop",
]
