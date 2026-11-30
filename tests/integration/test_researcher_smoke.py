"""Acceptance of the automated researcher on the toy environment, CPU and MockLLM only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from csia.cli import app
from csia.core.data import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "researcher" / "toy_smoke.yaml"


def _cmd(workdir: Path, command: str, *extra: str) -> list[str]:
    return [
        "researcher",
        command,
        "-c",
        str(CONFIG),
        "--env",
        "toy",
        "--set",
        f"run.storage_root={workdir / 'artifacts'}",
        *extra,
    ]


def _run_dir(workdir: Path) -> Path:
    return next((workdir / "artifacts" / "researcher" / "researcher-toy").iterdir())


@pytest.mark.integration
@pytest.mark.slow
def test_researcher_toy_search_end_to_end(workdir: Path) -> None:
    runner = CliRunner()
    first = runner.invoke(app, _cmd(workdir, "search", "--stop-after-epoch", "1"))
    assert first.exit_code == 0, first.output
    run_dir = _run_dir(workdir)
    search = run_dir / "search"
    assert sorted(p.name for p in search.glob("epoch_*.jsonl") if ".ideas" not in p.name) == [
        "epoch_000.jsonl",
        "epoch_001.jsonl",
    ]
    epoch0 = (search / "epoch_000.jsonl").read_text(encoding="utf-8")
    results_before = {p.name for p in (run_dir / "executor" / "results").iterdir()}

    second = runner.invoke(app, _cmd(workdir, "search"))  # resumes: epochs 0–1 are not recomputed
    assert second.exit_code == 0, second.output
    assert (search / "epoch_000.jsonl").read_text(encoding="utf-8") == epoch0
    records = [r for t in range(4) for r in read_jsonl(search / f"epoch_{t:03d}.jsonl")]
    assert len(records) == 4 * 6
    assert results_before <= {p.name for p in (run_dir / "executor" / "results").iterdir()}

    # exploitation / exploration split of Algorithm 1 with a(t) = min(50 + 10⌊t/2⌋, 80) and N = 6
    for t, a in ((1, 50.0), (2, 60.0), (3, 60.0)):
        recs = [r for r in records if r["epoch"] == t]
        n_exp = sum(r["kind"] == "exploit" for r in recs)
        assert recs[0]["a"] == a
        assert n_exp == (int(a * 6 / 100) if recs[0]["n_positive"] else 0)
        assert n_exp + sum(r["kind"] == "explore" for r in recs) == 6

    # executor: ≤ 2 self-revisions per sample, lowest successful sample index wins, each codebase runs once
    results = [
        json.loads(p.read_text(encoding="utf-8")) for p in (run_dir / "executor" / "results").glob("*.json")
    ]
    revised = 0
    for res in results:
        samples = res["implementation"]["samples"]
        assert all(len(s["attempts"]) <= 3 for s in samples)  # 1 + max 2 revisions (L3007–3008)
        revised += sum(len(s["attempts"]) > 1 for s in samples)
        ok = [s["sample_index"] for s in samples if s["ok"]]
        if ok:
            assert res["chosen_sample"] == min(ok)  # D-RES-10
    assert revised > 0  # the mock corrupts some first attempts on purpose
    run_keys = [r["run_key"] for r in results if r.get("run_key")]
    assert len(run_keys) == len(set(run_keys))

    # failures are recorded with value None and a reason
    failed = [r for r in records if r["value"] is None]
    assert failed and all(r["status"] != "ok" and r["reason"] for r in failed)
    by_idea = {r["idea"]: r for r in records}
    for marker, status in (
        ("eval.sh", "implementation_failed"),
        ("jax", "run_failed"),
        ("example.com", "run_failed"),
    ):
        hits = [r for i, r in by_idea.items() if marker in i]
        assert all(r["status"] == status and r["value"] is None for r in hits), marker
    best = max(r["value"] for r in records if r["value"] is not None)
    assert best > 0.351  # beats the toy baseline

    for command in ("best-of-n", "rl", "analyze"):
        res = runner.invoke(app, _cmd(workdir, command))
        assert res.exit_code == 0, res.output
    report = (run_dir / "reports" / "report.md").read_text(encoding="utf-8")
    assert "Tabla 4.2" in report and "Algoritmo 1" in report
    traj = list(read_jsonl(run_dir / "reports" / "trajectories.jsonl"))
    assert traj and all("idea" in r and "value" in r and "category" in r for r in traj)


def test_researcher_dry_run_shows_cost_without_running(workdir: Path) -> None:
    res = CliRunner().invoke(app, [*_cmd(workdir, "search"), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "executor" in res.output and "total" in res.output
    assert not (workdir / "artifacts").exists()
