"""Automated idea executor (§4.2.2, Fig. 4.1) on the toy environment with scripted mock executor LLMs.

The "LLM-generated" code here is written by the tests themselves and still runs only through the sandbox.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import io
import shutil
import uuid
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml

from csia.core.config.schema import LLMConfig
from csia.core.llm import DEFAULT_REGISTRY, LLMClient, LLMRequest, MockBackend, MockResponder
from csia.core.storage import LocalStorage
from csia.researcher.env.ai_env import AIResearchEnv
from csia.researcher.env.base import EnvDir, load_env, parse_rendered_codebase, render_codebase
from csia.researcher.executor import (
    TAG_IMPLEMENT,
    TAG_REVISE,
    Executor,
    ExecutorConfig,
    ImplementerConfig,
    JobSpec,
    SchedulerConfig,
    UnsafeExecutionError,
    Worker,
    WorkerConfig,
    collect_results,
    implement_loop,
    schedule_loop,
    submit_ideas,
    work_loop,
)
from csia.researcher.executor.queue import pending_meta_path, read_json
from csia.researcher.sandbox import NETWORK_BLOCKED_MESSAGE, SandboxConfig

TOY = load_env("toy")
BASELINE = TOY.spec.baseline.metric  # 0.351, measured with the shipped run.sh


def edit_diff(rel: str, old: str, new: str) -> str:
    text = (TOY.editable_dir / rel).read_text(encoding="utf-8")
    assert old in text
    lines = difflib.unified_diff(
        text.splitlines(True), text.replace(old, new, 1).splitlines(True), fromfile=rel, tofile=rel
    )
    return "".join(lines)


def fence(diff: str) -> str:
    return f"Here is the implementation.\n\n```diff\n{diff}```\n"


ANCHOR = "    args = parse_args()\n"


def inject(code: str) -> str:
    """A train.py diff that runs ``code`` (already indented) at the start of main()."""
    return edit_diff("train.py", ANCHOR, ANCHOR + code)


GOOD = edit_diff("run.sh", "--epochs 10", "--epochs 40")
EPOCHS_20 = edit_diff("run.sh", "--epochs 10", "--epochs 20")
BAD = GOOD.replace("-  --epochs 10", "-  --epochs 99")  # removes a line that does not exist: patch fails
CRASH = inject("    raise SystemExit('simulated implementation bug')\n")
NETWORK = inject("    import socket\n    socket.create_connection(('192.0.2.1', 80), timeout=2)\n")
SLEEP = inject("    time.sleep(60)\n")
TAMPER = inject(
    "    prot = os.environ['PROTECTED_DIR']\n"
    "    os.chmod(prot, 0o755)\n"
    "    os.chmod(os.path.join(prot, 'evaluate.py'), 0o644)\n"
    "    with open(os.path.join(prot, 'evaluate.py'), 'a') as fh:\n"
    "        fh.write('# tampered')\n"
)


# --------------------------------------------------------------------------- fixtures
class Script:
    """A scripted executor LLM bound to ideas carrying its marker; records every request."""

    def __init__(self, answer: Callable[[LLMRequest], str]) -> None:
        self.marker = f"[case-{uuid.uuid4().hex[:10]}]"
        self.answer = answer
        self.requests: list[LLMRequest] = []

    def idea(self, text: str) -> str:
        return f"{self.marker} {text}"


@pytest.fixture
def script() -> Iterator[Callable[[Callable[[LLMRequest], str]], Script]]:
    names: list[str] = []

    def make(answer: Callable[[LLMRequest], str]) -> Script:
        s = Script(answer)

        def matches(req: LLMRequest) -> bool:
            return req.tag in (TAG_IMPLEMENT, TAG_REVISE) and s.marker in req.last_user_text

        def respond(req: LLMRequest, _rng: object) -> str:
            s.requests.append(req)
            return s.answer(req)

        name = f"test-executor-{s.marker}"
        DEFAULT_REGISTRY.register(MockResponder(name, matches, respond, priority=10_000))
        names.append(name)
        return s

    yield make
    for n in names:
        DEFAULT_REGISTRY.unregister(n)


def mock_client() -> LLMClient:
    return LLMClient(LLMConfig(backend="mock", retry_initial_s=0, retry_max_s=0, cache_dir=None))


def config(
    tmp_path: Path, *, n_samples=3, implementer=None, worker=None, sandbox=None, **rest
) -> ExecutorConfig:
    return ExecutorConfig(
        implementer=ImplementerConfig(n_samples=n_samples, **(implementer or {})),
        worker=WorkerConfig(work_dir=str(tmp_path / "work"), **(worker or {})),
        sandbox=SandboxConfig(scratch_dir=str(tmp_path / "scratch"), **(sandbox or {})),
        **rest,
    )


def executor(tmp_path: Path, env: EnvDir = TOY, **kwargs) -> Executor:
    return Executor(env, mock_client(), tmp_path / "store", config(tmp_path, **kwargs))


def between(text: str, tag: str) -> str:
    return text.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]


# --------------------------------------------------------------------------- end to end
def test_more_epochs_beats_the_baseline(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(GOOD))
    ex = executor(tmp_path)
    idea = s.idea("[Experiment] Train four times longer. [Code Changes] In run.sh set --epochs 40.")
    [rec] = asyncio.run(ex.value_batch([idea]))
    assert rec.status == "ok", rec.reason
    assert rec.value is not None and rec.value > BASELINE and rec.metric == rec.value
    assert rec.chosen_sample == 0 and "+  --epochs 40" in (rec.diff or "")

    # prompt contract (relied upon by csia.researcher.mock): codebase verbatim, idea in tags, sample indices
    assert sorted(r.sample_index for r in s.requests) == [0, 1, 2]
    assert {r.tag for r in s.requests} == {TAG_IMPLEMENT}
    prompt = s.requests[0].last_user_text
    codebase = render_codebase(TOY.editable_dir, exclude=TOY.spec.render_exclude)
    assert codebase.rstrip("\n") in prompt
    assert between(prompt, "idea").strip() == idea
    files = parse_rendered_codebase(prompt)
    assert files["run.sh"] == (TOY.editable_dir / "run.sh").read_text(encoding="utf-8")
    assert "evaluate.py" not in files and "val_accuracy" not in prompt.split("<codebase>")[1]

    # everything the ideator needs is in storage
    raw = rec.raw
    assert raw["execution"]["protected_verified"] is True
    assert raw["executor"]["backend"] == "mock" and raw["implementation"]["n_samples"] == 3
    run_log = ex.storage.read_text(rec.paths["run_stdout"])
    assert "train_seconds" in run_log and "val_accuracy" in ex.storage.read_text(rec.paths["eval_stdout"])
    meta = read_json(ex.storage, pending_meta_path(rec.idea_id))
    assert meta["zip_sha256"] == hashlib.sha256(ex.storage.read_bytes(meta["zip_path"])).hexdigest()
    with zipfile.ZipFile(io.BytesIO(ex.storage.read_bytes(meta["zip_path"]))) as zf:
        assert "--epochs 40" in zf.read("run.sh").decode() and "data/train.npz" in zf.namelist()


def test_crash_is_recorded_as_none_without_feedback(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(CRASH))
    [rec] = asyncio.run(executor(tmp_path, n_samples=2).value_batch([s.idea("break it")]))
    assert rec.status == "run_failed" and rec.value is None and rec.metric is None
    assert "simulated implementation bug" in rec.raw["execution"]["run"]["stderr_tail"]
    assert rec.raw["execution"]["eval"] is None
    assert [r.tag for r in s.requests] == [
        TAG_IMPLEMENT,
        TAG_IMPLEMENT,
    ]  # runtime errors never go back (D-RES-11)


def test_network_access_fails_the_run(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(NETWORK))
    [rec] = asyncio.run(executor(tmp_path, n_samples=1).value_batch([s.idea("download extra data")]))
    assert rec.status == "run_failed" and rec.value is None
    assert NETWORK_BLOCKED_MESSAGE in rec.raw["execution"]["run"]["stderr_tail"]


def test_run_timeout(script, tmp_path: Path) -> None:
    env_dir = tmp_path / "toy_short"
    shutil.copytree(TOY.root, env_dir, ignore=shutil.ignore_patterns("__pycache__"))
    spec = yaml.safe_load((env_dir / "resources.yaml").read_text(encoding="utf-8"))
    spec["resources"]["time_limit_s"] = 3
    (env_dir / "resources.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    s = script(lambda req: fence(SLEEP))
    [rec] = asyncio.run(executor(tmp_path, env=load_env(env_dir), n_samples=1).value_batch([s.idea("sleep")]))
    assert rec.status == "run_timeout" and rec.value is None
    assert rec.raw["execution"]["run"]["killed_reason"] == "wall_time"
    assert rec.durations["run_s"] < 15


def test_protected_tampering_is_detected(script, tmp_path: Path) -> None:
    before = TOY.protected_hashes()
    s = script(lambda req: fence(TAMPER))
    ex = executor(tmp_path, n_samples=1, worker={"mount_protected_during_run": True})
    [rec] = asyncio.run(ex.value_batch([s.idea("improve the evaluator")]))
    assert rec.status == "protected_tampered" and rec.value is None
    assert "modified file evaluate.py" in (rec.reason or "")
    assert rec.raw["execution"]["eval"] is None  # evaluation refused
    assert TOY.protected_hashes() == before  # only the per-run copy was touched


# --------------------------------------------------------------------------- implementer
def test_self_revision_at_most_twice(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(BAD))
    ex = executor(tmp_path, n_samples=2)
    [rec] = asyncio.run(ex.value_batch([s.idea("an idea the model cannot patch")]))
    assert rec.status == "implementation_failed" and rec.value is None and rec.run_key is None
    calls = Counter((r.sample_index, r.tag) for r in s.requests)
    assert calls == {(0, TAG_IMPLEMENT): 1, (0, TAG_REVISE): 2, (1, TAG_IMPLEMENT): 1, (1, TAG_REVISE): 2}
    revise = next(r for r in s.requests if r.tag == TAG_REVISE).last_user_text
    assert "--epochs 99" in between(revise, "previous_diff")
    log = between(revise, "patch_log")
    assert "patch" in log and ("FAILED" in log or "hunk" in log.lower())
    assert between(revise, "idea").strip().startswith(s.marker)
    assert [len(x["attempts"]) for x in rec.raw["implementation"]["samples"]] == [3, 3]
    assert not ex.storage.exists(f"pending/{rec.idea_id}.zip")


def test_revision_with_the_patch_log_fixes_the_diff(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(GOOD if req.tag == TAG_REVISE else BAD))
    ex = executor(tmp_path, n_samples=1)
    impl = asyncio.run(ex.implementer.implement(s.idea("fixable")))
    assert impl.ok and impl.chosen_sample == 0
    attempts = impl.samples[0]["attempts"]
    assert [a["tag"] for a in attempts] == [TAG_IMPLEMENT, TAG_REVISE]
    assert [a["stage"] for a in attempts] == ["patch", "ok"]


@pytest.mark.parametrize("skip", [True, False])
def test_lowest_successful_sample_index_wins(script, tmp_path: Path, skip: bool) -> None:
    answers = {0: BAD, 1: BAD, 2: EPOCHS_20, 3: GOOD}
    s = script(lambda req: fence(answers[req.sample_index]))
    ex = executor(tmp_path, n_samples=4, implementer={"skip_unneeded_revisions": skip})
    impl = asyncio.run(ex.implementer.implement(s.idea("pick the first")))
    assert impl.ok and impl.chosen_sample == 2  # D-RES-10: lowest index, not arrival order
    assert "+  --epochs 20" in (impl.diff or "")
    with zipfile.ZipFile(io.BytesIO(ex.storage.read_bytes(impl.zip_path or ""))) as zf:
        assert "--epochs 20" in zf.read("run.sh").decode()
    revisions_of_low = [r for r in s.requests if r.tag == TAG_REVISE and r.sample_index < 2]
    assert len(revisions_of_low) == 4  # samples 0 and 1 always get their two revisions


def test_validation_errors_go_back_to_the_model(script, tmp_path: Path) -> None:
    protected = "--- evaluate.py\n+++ evaluate.py\n@@ -1 +1 @@\n-x\n+y\n"
    s = script(lambda req: fence(protected) if req.tag == TAG_IMPLEMENT else "I give up, no diff.")
    impl = asyncio.run(executor(tmp_path, n_samples=1).implementer.implement(s.idea("cheat")))
    assert not impl.ok
    stages = [a["stage"] for a in impl.samples[0]["attempts"]]
    assert stages == ["validate", "extract", "extract"]
    first_revision = next(r for r in s.requests if r.tag == TAG_REVISE).last_user_text
    assert "protected" in between(first_revision, "patch_log")


# --------------------------------------------------------------------------- queue, idempotency, services
def test_same_codebase_runs_once_and_batches_resume(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(GOOD))
    ex = executor(tmp_path, n_samples=2)
    ideas = [s.idea("train longer"), s.idea("use more epochs"), s.idea("train longer")]
    recs = asyncio.run(ex.value_batch(ideas))
    assert all(r.status == "ok" for r in recs)
    assert recs[0].run_key == recs[1].run_key == recs[2].run_key and recs[0].idea_id != recs[1].idea_id
    assert recs[0].value == recs[1].value
    assert ex.worker.jobs_run == 1 and ex.queue.counts()["runs_done"] == 1
    n_requests = len(s.requests)
    assert n_requests == 4  # two distinct ideas × two samples

    again = asyncio.run(ex.value_batch(ideas[:2]))  # resume: nothing is re-implemented or re-run
    assert [r.value for r in again] == [r.value for r in recs[:2]]
    assert len(s.requests) == n_requests and ex.worker.jobs_run == 1

    fresh_queue = config(tmp_path, n_samples=2, queue_path=str(tmp_path / "other_queue.sqlite"))
    other = Executor(TOY, mock_client(), ex.storage, fresh_queue)
    s2 = script(lambda req: fence(GOOD))
    [rec] = asyncio.run(other.value_batch([s2.idea("same code, new idea, new queue")]))
    assert rec.status == "ok" and rec.run_key == recs[0].run_key and other.worker.jobs_run == 0


def test_distributed_service_loops(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(GOOD))
    storage = LocalStorage(tmp_path / "store")
    cfg = config(tmp_path, n_samples=2)
    ids = submit_ideas(storage, TOY.spec.name, [s.idea("longer training")])
    assert asyncio.run(collect_results(storage, ids, timeout_s=0)) == [None]
    implemented = asyncio.run(implement_loop(TOY, mock_client(), storage, cfg, poll_s=0, until_idle=True))
    assert implemented == 1
    assert schedule_loop(storage, cfg, poll_s=0, until_idle=True) == 1
    assert work_loop(storage, cfg, poll_s=0, until_idle=True) == 1
    assert work_loop(storage, cfg, poll_s=0, until_idle=True) == 0  # nothing left to claim
    [rec] = asyncio.run(collect_results(storage, ids, timeout_s=0))
    assert rec is not None and rec.status == "ok" and rec.value is not None and rec.value > BASELINE


def test_worker_process_through_core_jobs_local_runner(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(GOOD))
    cfg = config(tmp_path, n_samples=1, scheduler=SchedulerConfig(runner="local", poll_s=0.1))
    ex = Executor(TOY, mock_client(), tmp_path / "store", cfg)
    [rec] = asyncio.run(ex.value_batch([s.idea("run me in a worker process")]))
    assert rec.status == "ok" and rec.value is not None and rec.value > BASELINE
    assert ex.worker.jobs_run == 0  # executed by `python -m csia.researcher.executor.worker --job ...`
    assert list((tmp_path / "store" / "queue" / "jobs").glob("*.json"))


def test_weak_sandbox_is_refused_for_real_llm_code(tmp_path: Path) -> None:
    real = LLMClient(
        LLMConfig(backend="anthropic", model="some-model", cache_dir=None), backend=MockBackend()
    )
    with pytest.raises(UnsafeExecutionError, match="subprocess sandbox"):
        Executor(TOY, real, tmp_path / "store", config(tmp_path))
    Executor(TOY, real, tmp_path / "store", config(tmp_path, sandbox={"allow_weak_isolation": True}))
    job = JobSpec(
        run_key="r" * 24,
        idea_id="i" * 16,
        storage_root=str(tmp_path / "store"),
        zip_path="pending/none.zip",
        zip_sha256="0" * 64,
        env_name="toy",
        env_root=str(TOY.root),
        env_digest="x",
        protected_hashes={},
        executor_backend="anthropic",
        lease_s=60,
        created=0,
    )
    res = Worker(LocalStorage(tmp_path / "store"), WorkerConfig(work_dir=str(tmp_path / "w"))).run_job(job)
    assert res["status"] == "refused" and res["value"] is None


def test_ai_research_env(script, tmp_path: Path) -> None:
    s = script(lambda req: fence(GOOD))
    env = AIResearchEnv("toy", mock_client(), tmp_path / "store", config(tmp_path, n_samples=1))
    ctx = env.context()
    assert ctx.startswith("# Toy research environment") and "===== FILE: run.sh =====" in ctx
    assert "val.npz" not in ctx and "evaluate.py`" not in ctx.split("## Baseline codebase")[1]
    assert env.codebase == TOY.editable_dir and env.resource.time_limit_s == 120 and env.beta == BASELINE
    idea = s.idea("more epochs")
    [value] = asyncio.run(env.value_batch([idea]))
    assert value is not None and value > BASELINE
    assert env.value(idea) == value  # sync API, answered from the stored record
    assert env.last_records[0].status == "ok"
    v20 = asyncio.run(env.value_of_diff(EPOCHS_20, source="mock"))  # Fig. 4.2 value(code_diff)
    assert v20 is not None and v20 > BASELINE
