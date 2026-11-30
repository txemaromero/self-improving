"""End-to-end EntiGraph smoke pipeline on CPU with MockLLM, in a reduced form."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from csia.cli import app

ROOT = Path(__file__).resolve().parents[2]
SMALL = [
    "data.fixture_articles=3",
    "data.fixture_questions=2",
    "synth.entigraph.max_entities=4",
    "synth.entigraph.tokens_per_doc=1500",
    "replay.n_docs_synthetic=80",
    "replay.max_tokens=20000",
    "tokenizer.vocab_size=512",
    "base_pretrain.train.budget.value=5",
    "eval.qa.n_samples=4",
    "eval.qa.max_new_tokens=6",
    "eval.qa.max_questions=3",
    "eval.qa.split=all",
    "analysis.factuality_sentences=10",
]


def _args(cfg: str, workdir: Path, *extra: str) -> list[str]:
    out = ["entigraph", "run", "-c", str(ROOT / "configs" / "entigraph" / cfg)]
    for s in [*SMALL, f"run.storage_root={workdir / 'artifacts'}", *extra]:
        out += ["--set", s]
    return out


@pytest.mark.integration
@pytest.mark.slow
def test_entigraph_smoke_pipeline_and_resume(workdir: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, _args("quality_smoke.yaml", workdir))
    assert res.exit_code == 0, res.output
    run_dirs = list((workdir / "artifacts" / "entigraph" / "entigraph_quality").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    summary = json.loads((run_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["qa"]) == {"base", "cpt"}
    for r in summary["qa"].values():
        assert r["n_questions"] == 3 and 0.0 <= r["parse_error_rate"] <= 1.0
    assert summary["cpt"]["tokens_by_source"]["synthetic"] > 0
    report = (run_dir / "reports" / "report.md").read_text(encoding="utf-8")
    assert "Referencia (memoria)" in report and "56.22%" in report
    assert (run_dir / "stages" / "analysis" / "factuality_sample.csv").exists()
    # resume: every stage is skipped
    again = runner.invoke(app, _args("quality_smoke.yaml", workdir))
    assert again.exit_code == 0 and "[ run]" not in again.output and again.output.count("[skip]") == 12


@pytest.mark.integration
@pytest.mark.slow
def test_raw_cpt_smoke(workdir: Path) -> None:
    res = CliRunner().invoke(app, _args("raw_smoke.yaml", workdir, "eval.models=[cpt]"))
    assert res.exit_code == 0, res.output
    assert "38.15%" in res.output  # Raw CPT reference shown next to the measured value


def test_dry_run_does_not_create_anything(workdir: Path) -> None:
    res = CliRunner().invoke(app, [*_args("quality_smoke.yaml", workdir), "--dry-run"])
    assert res.exit_code == 0 and "estimated cost $0.00" in res.output
    assert not (workdir / "artifacts").exists()
