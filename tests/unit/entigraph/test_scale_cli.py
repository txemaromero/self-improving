"""`csia entigraph scale`: --dry-run (grid, CPT steps and tokens, synthesis cost) and --resume/--no-resume."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from csia.cli import app
from csia.core.config import load_config
from csia.core.jobs import Job, JobResult, JobStatus
from csia.core.train import MixturePlan
from csia.entigraph import scale as scale_mod
from csia.entigraph.config import EntiGraphRunConfig
from csia.entigraph.scale import finished_points, render_scale_plan, run_scale, scale_jobs, scale_plan

ROOT = Path(__file__).resolve().parents[3]
SMOKE = ROOT / "configs" / "entigraph" / "scale_smoke.yaml"


def _cfg(**over: Any) -> EntiGraphRunConfig:
    base: dict[str, Any] = {
        "scale": {"grid_tokens": [1_000, 4_000]},
        "cpt": {
            "seq_len": 128,
            "batch_size": 16,
            "mixture": {"synthetic": 0.9, "replay": 0.1},
            "budget": {"kind": "epochs", "value": 2, "source": "synthetic"},
        },
        "replay": {"max_tokens": 50_000},
    }
    base.update(over)
    return EntiGraphRunConfig.model_validate(base)


def test_scale_plan_matches_the_cpt_mixture_plan() -> None:
    cfg = _cfg()
    rows = scale_plan(cfg)
    assert [r["synthetic_tokens"] for r in rows] == [1_000, 4_000]
    for r in rows:
        # what run_cpt would plan: ceil(n / seq_len) synthetic blocks, 2 epochs, replay coin 0.1 (Ap. A.2)
        plan = MixturePlan(cfg.cpt, {"synthetic": -(-r["synthetic_tokens"] // 128), "replay": 50_000 // 128})
        assert r["cpt_steps"] == plan.total_steps
        assert r["cpt_tokens"] == plan.total_steps * 16 * 128
    assert rows[1]["cpt_steps"] > rows[0]["cpt_steps"]
    text = render_scale_plan(rows, [True, False], tokens_per_s=6090)
    assert "done (reused)" in text and "to run" in text and "total CPT tokens" in text


def test_scale_plan_without_replay_trains_on_synthetic_only() -> None:
    cpt = {
        "seq_len": 64,
        "batch_size": 4,
        "mixture": {"synthetic": 1.0, "replay": 0.0},  # replay weight 0: run_cpt drops the source
        "budget": {"kind": "epochs", "value": 1, "source": "synthetic"},
    }
    (row,) = scale_plan(_cfg(cpt=cpt, scale={"grid_tokens": [640]}))
    assert row["cpt_steps"] == 3  # 10 blocks of 64 tokens, 4 per step, 1 epoch
    assert row["source_fraction"] == {"synthetic": 1.0}


def test_scale_jobs_pass_no_resume() -> None:
    cfg = _cfg()
    resumed = scale_jobs("cfg.yaml", cfg, [], "corpus")
    fresh = scale_jobs("cfg.yaml", cfg, [], "corpus", resume=False)
    assert all("--no-resume" not in j.command for j in resumed)
    assert all(j.command[-1] == "--no-resume" for j in fresh)


def test_grid_points_of_different_configs_never_share_a_directory() -> None:
    # Regression: points lived in <run.name>/scale-<n>, so two grids with the same run.name but different
    # configs overwrote each other and collect() could read the other grid's summary.json.
    a, b = _cfg(), _cfg(cpt={"seq_len": 64, "batch_size": 16})
    assert a.run.name == b.run.name
    assert scale_mod.scale_run_dir(a, 1_000) != scale_mod.scale_run_dir(b, 1_000)
    job = scale_jobs("cfg.yaml", a, [], "corpus")[0]
    run_id = job.command[job.command.index("--set", len(job.command) - 2) + 1].split("=", 1)[1]
    assert scale_mod.scale_run_dir(a, 1_000).name == run_id  # the job writes where collect() reads


def test_scale_job_ids_do_not_depend_on_how_the_cwd_is_spelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # finished grid points are found by job id, which hashes the workdir (csia.core.jobs.Job.id)
    monkeypatch.chdir(tmp_path)
    jobs = scale_jobs("cfg.yaml", _cfg(), [], "corpus")
    assert {j.workdir for j in jobs} == {str(tmp_path.resolve())}
    if sys.platform == "win32":  # a shell may report the same directory as c:\… or C:\…
        here = str(tmp_path)
        monkeypatch.chdir(here[0].swapcase() + here[1:])
        assert [j.id for j in scale_jobs("cfg.yaml", _cfg(), [], "corpus")] == [j.id for j in jobs]


class _FakeRunner:
    """Stands in for the local runner: records which cached results existed when it was asked to run."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.seen_cached: list[bool] = []

    def result_path(self, job: Job) -> Path:
        return self.log_dir / f"{job.id}.result.json"

    def run(self, jobs: list[Job]) -> list[JobResult]:
        self.seen_cached = [self.result_path(j).exists() for j in jobs]
        return [JobResult(j.id, JobStatus.SUCCEEDED, 0, "log") for j in jobs]


@pytest.mark.parametrize("resume", [True, False])
def test_run_scale_reuses_finished_points_only_with_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    cfg = _cfg(run={"storage_root": str(tmp_path / "art")})
    log_dir = tmp_path / "jobs"
    log_dir.mkdir()
    fake = _FakeRunner(log_dir)
    monkeypatch.setattr(scale_mod, "make_runner", lambda kind, log, **kw: fake)
    first = scale_jobs("cfg.yaml", cfg, [], "corpus", resume=resume)[0]
    done = JobResult(first.id, JobStatus.SUCCEEDED, 0, "log")
    fake.result_path(first).write_text(json.dumps(done.to_json()), encoding="utf-8")
    assert finished_points(scale_jobs("cfg.yaml", cfg, [], "corpus", resume=resume), log_dir) == [True, False]
    rows = run_scale("cfg.yaml", cfg, [], "corpus", log_dir, resume=resume)
    # with --resume the runner sees the finished point (and returns it without launching it again);
    # with --no-resume its result file is dropped first, so every point is launched
    assert fake.seen_cached == [resume, False]
    assert [r["status"] for r in rows] == ["missing", "missing"]  # no summaries written by the fake jobs


def _invoke(*args: str, root: Path) -> Any:
    argv = ["entigraph", *args, "-c", str(SMOKE), "--set", f"run.storage_root={root.as_posix()}"]
    return CliRunner().invoke(app, argv)


def test_scale_dry_run_runs_nothing(tmp_path: Path) -> None:
    root = tmp_path / "art"
    res = _invoke("scale", "--dry-run", root=root)
    assert res.exit_code == 0, res.output
    assert "[ run] synth" in res.output and "estimated cost $0.00" in res.output  # MockLLM
    for n in ("2,000", "6,000", "12,000"):  # configs/entigraph/scale_smoke.yaml grid
        assert n in res.output
    assert "CPT steps" in res.output and "6,090 tok/s" in res.output
    assert not root.exists()


def test_scale_dry_run_marks_finished_points_and_no_resume(tmp_path: Path) -> None:
    root = tmp_path / "art"
    assert _invoke("synth", root=root).exit_code == 0  # data + synth only (MockLLM, fixture corpus)
    overrides = [f"run.storage_root={root.as_posix()}"]
    cfg = load_config(SMOKE, EntiGraphRunConfig, overrides)
    run_dir = next((root / "entigraph" / "entigraph_scale").iterdir())
    marker = json.loads((run_dir / "stages" / "synth" / "_SUCCESS").read_text(encoding="utf-8"))
    jobs = scale_jobs(SMOKE, cfg, overrides, marker["outputs"]["corpus_dir"])
    (run_dir / "scale_jobs").mkdir()
    done = JobResult(jobs[0].id, JobStatus.SUCCEEDED, 0, "log")
    (run_dir / "scale_jobs" / f"{jobs[0].id}.result.json").write_text(json.dumps(done.to_json()))
    res = _invoke("scale", "--dry-run", root=root)
    assert res.exit_code == 0, res.output
    assert "[skip] synth" in res.output
    assert res.output.count("done (reused)") == 1 and res.output.count("to run") == 2
    again = _invoke("scale", "--dry-run", "--no-resume", root=root)
    assert again.exit_code == 0 and "[ run] synth: --no-resume" in again.output
    assert "done (reused)" not in again.output
