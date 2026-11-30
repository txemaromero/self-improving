import sys
from pathlib import Path

import pytest

from csia.core.jobs import Job, JobStatus, KubernetesRunner, LocalRunner, Resources, SlurmRunner, make_runner
from csia.core.llm import CostEstimate
from csia.core.pipeline import Pipeline, Stage, StageContext, render_plan


def py(code: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code)


def test_local_runner_success_failure_timeout_and_resume(tmp_path: Path) -> None:
    ok = Job("ok", py("print('hi')"))
    bad = Job("bad", py("import sys; sys.exit(3)"))
    slow = Job("slow", py("import time; time.sleep(30)"), resources=Resources(time_limit_s=1))
    runner = LocalRunner(tmp_path / "logs", max_parallel=3)
    res = runner.run([ok, bad, slow])
    assert [r.status for r in res] == [JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.TIMEOUT]
    assert "hi" in Path(res[0].log_path).read_text()
    assert res[1].returncode == 3
    # resume: the successful job is not re-run, the failed one is
    again = LocalRunner(tmp_path / "logs").run([ok, bad])
    assert again[0].duration_s == res[0].duration_s and again[1].status == JobStatus.FAILED


def test_job_id_is_content_hash() -> None:
    assert Job("a", ("x",)).id == Job("a", ("x",)).id
    assert Job("a", ("x",)).id != Job("a", ("y",)).id


def test_cluster_runners_render(tmp_path: Path) -> None:
    job = Job(
        "train",
        ("python", "-m", "csia", "x y"),
        workdir="/w",
        env=(("SEED", "1"),),
        resources=Resources(cpus=8, gpus=2, memory_gb=64, time_limit_s=3725),
    )
    script = SlurmRunner(tmp_path, partition="gpu").render(job)
    assert "#SBATCH --gres=gpu:2" in script and "#SBATCH --time=01:02:05" in script
    assert "#SBATCH --partition=gpu" in script and "'x y'" in script and "export SEED=1" in script
    manifest = KubernetesRunner(tmp_path, image="csia:latest").render(job)
    limits = manifest["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]
    assert limits["nvidia.com/gpu"] == "2" and manifest["spec"]["activeDeadlineSeconds"] == 3725
    with pytest.raises(ValueError):
        make_runner("pbs", tmp_path)


def test_pipeline_resume_and_invalidation(tmp_path: Path) -> None:
    calls: list[str] = []

    def stage(name: str):  # type: ignore[no-untyped-def]
        def fn(ctx: StageContext) -> dict[str, object]:
            calls.append(name)
            prev = sum(int(v.get("n", 0)) for v in ctx.outputs.values())
            return {"n": prev + 1}

        return fn

    def build(b_cfg: int) -> Pipeline:
        return Pipeline(
            tmp_path,
            [
                Stage("a", stage("a"), {"x": 1}),
                Stage("b", stage("b"), {"y": b_cfg}),
                Stage("c", stage("c"), None),
            ],
        )

    r1 = build(1).run()
    assert r1.ran == ["a", "b", "c"] and r1.outputs["c"] == {"n": 4}
    r2 = build(1).run()
    assert r2.ran == [] and r2.skipped == ["a", "b", "c"] and r2.outputs["c"] == {"n": 4}
    r3 = build(2).run()  # changing b re-runs b and everything after it
    assert r3.skipped == ["a"] and r3.ran == ["b", "c"]
    r4 = build(2).run(resume=False)
    assert r4.ran == ["a", "b", "c"]
    assert calls.count("a") == 2


def test_pipeline_rerun_starts_clean_but_interrupted_stage_resumes(tmp_path: Path) -> None:
    seen: list[bool] = []

    def writer(ctx: StageContext) -> dict[str, object]:
        partial = ctx.stage_dir / "partial.txt"
        seen.append(partial.exists())
        partial.write_text("x", encoding="utf-8")
        return {}

    def build(cfg: int) -> Pipeline:
        return Pipeline(tmp_path, [Stage("w", writer, {"k": cfg})])

    (tmp_path / "stages" / "w").mkdir(parents=True)
    (tmp_path / "stages" / "w" / "partial.txt").write_text("from an interrupted run", encoding="utf-8")
    build(1).run()  # "not run yet": the interrupted stage's files are kept (resume)
    build(2).run()  # config changed: the stage directory is emptied first (D-CORE-8)
    build(2).run(resume=False)
    assert seen == [True, False, False]


def test_pipeline_dry_run_shows_costs(tmp_path: Path) -> None:
    ran: list[str] = []
    p = Pipeline(
        tmp_path,
        [
            Stage(
                "synth",
                lambda ctx: ran.append("x") or {},
                {"k": 1},
                estimate=lambda: CostEstimate(10, 1000, 500, 1.25),
            )
        ],
    )
    res = p.run(dry_run=True)
    assert ran == [] and res.plan[0].action == "run"
    text = render_plan(res.plan)
    assert "$1.25" in text and "synth" in text
