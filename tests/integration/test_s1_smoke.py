"""End-to-end s1 smoke pipeline on CPU with MockLLM, in a reduced form."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from csia.cli import app
from csia.s1.data.schema import load_examples

ROOT = Path(__file__).resolve().parents[2]
SMALL = [
    "data.synthetic_n=200",
    "select.n=40",
    "sft.train.budget.value=1",
    "eval.synthetic_n=4",
    "eval.majority.n_samples=2",
    "eval.majority.ks=[2]",
]


def _args(workdir: Path, *extra: str) -> list[str]:
    out = ["s1", "run", "-c", str(ROOT / "configs" / "s1" / "s1k_smoke.yaml")]
    for s in [*SMALL, f"run.storage_root={workdir / 'artifacts'}", *extra]:
        out += ["--set", s]
    return out


@pytest.mark.integration
@pytest.mark.slow
def test_s1_smoke_pipeline(workdir: Path) -> None:
    res = CliRunner().invoke(app, _args(workdir))
    assert res.exit_code == 0, res.output
    run_dir = next((workdir / "artifacts" / "s1" / "s1k").iterdir())
    stages = run_dir / "stages"
    s1k = load_examples(stages / "select" / "s1k.jsonl")
    assert len(s1k) == 40 and len({e.id for e in s1k}) == 40  # exactly N, Algorithm 2
    graded = load_examples(stages / "domains" / "quality.jsonl")
    pre = [e for e in graded if e.teacher_correct and e.source in ("AIME", "GPQA")]
    assert {e.id for e in pre} <= {e.id for e in s1k}  # every correct AIME/GPQA question is pre-selected
    hard_ids = {e.id for e in load_examples(stages / "domains" / "difficulty.jsonl")}
    pre_ids = {e.id for e in pre} | {
        e.id for e in graded if e.teacher_correct and e.source == "MATH" and (e.thinking_length or 0) > 300
    }
    assert all(e.id in hard_ids or e.id in pre_ids for e in s1k)  # the rest comes from the hard pool
    summary = json.loads((run_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    results = summary["eval"]["results"]
    assert {"base", "s1k"} <= set(results)
    wait = results["s1k"]
    for bench in wait.values():
        assert bench["wait-2"]["avg_ignored"] <= 2 and bench["max-16"]["avg_thinking_tokens"] <= 16 + 1
    report = (run_dir / "reports" / "report.md").read_text(encoding="utf-8")
    assert "Referencia (memoria)" in report and "Embudo" in report


def test_s1_dry_run(workdir: Path) -> None:
    res = CliRunner().invoke(app, [*_args(workdir), "--dry-run"])
    assert res.exit_code == 0 and "select" in res.output
    assert not (workdir / "artifacts").exists()
