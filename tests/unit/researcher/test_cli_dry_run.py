"""``--dry-run`` of the researcher commands: offline, credential-free, and without side effects."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from csia.cli import app
from csia.core.config import load_config
from csia.core.data import write_jsonl
from csia.core.run import run_dir_for
from csia.researcher.config import ResearcherRunConfig
from csia.researcher.pipeline import estimate_analysis
from csia.researcher.runner import estimate_search_cost, pricing_client

ROOT = Path(__file__).resolve().parents[3]
SMOKE = ROOT / "configs" / "researcher" / "toy_smoke.yaml"
GRPO = ROOT / "configs" / "researcher" / "grpo_paper.yaml"
GPT5 = ["ideator.llm.backend=openai", "ideator.llm.model=gpt-5", "ideator.llm.api_key_env=OPENAI_API_KEY"]


def _flat(text: str) -> str:
    return " ".join(text.split())  # rich wraps long lines


def _analyze(workdir: Path, *extra: str) -> list[str]:
    return ["researcher", "analyze", "-c", str(SMOKE), "--set", f"run.storage_root={workdir / 'a'}", *extra]


def test_analyze_dry_run_before_any_run_estimates_the_planned_search(workdir: Path) -> None:
    res = CliRunner().invoke(app, [*_analyze(workdir), "--dry-run"])
    assert res.exit_code == 0, res.output
    out = _flat(res.output)
    assert "the 24 planned search ideas" in out and "$0.00" in out  # toy_smoke: 6 × 4 batches; MockLLM
    assert not (workdir / "a").exists()  # nothing written: no run directory, no reports


def test_analyze_dry_run_prices_the_executed_ideas_without_calling_the_judge(workdir: Path) -> None:
    cfg = load_config(SMOKE, ResearcherRunConfig, [f"run.storage_root={workdir / 'a'}"])
    run_dir = run_dir_for(cfg, "researcher")
    ideas = [
        {"epoch": 0, "idea": f"[Experiment] idea {k}\n[Code Changes] none", "value": None} for k in range(3)
    ]
    write_jsonl(run_dir / "search" / "epoch_000.jsonl", ideas)
    write_jsonl(run_dir / "best_of_n" / "epoch_000.jsonl", ideas[:2])
    res = CliRunner().invoke(app, [*_analyze(workdir), "--dry-run"])
    assert res.exit_code == 0, res.output
    out = _flat(res.output)
    assert "5 executed ideas (3 search, 2 best-of-N)" in out and "5 requests" in out
    assert not (run_dir / "reports").exists()  # no classification, no report, no trajectories


def test_analyze_dry_run_without_classification_costs_nothing() -> None:
    cfg = load_config(SMOKE, ResearcherRunConfig, ["analysis.classify=false"])
    est, what = estimate_analysis(cfg, Path("does-not-exist"))
    assert est.usd == 0.0 and est.n_requests == 0 and "classify = false" in what


def test_paper_dry_run_needs_no_backend_nor_credentials() -> None:
    # conftest sets CSIA_FORBID_REAL_LLM: building an Anthropic/OpenAI backend would raise here, and the
    # OpenAI SDK refuses to build a client without OPENAI_API_KEY. Estimates only need the price table.
    cfg = load_config(GRPO, ResearcherRunConfig)
    parts = estimate_search_cost(cfg, method="best_of_n")
    assert parts["ideator"].usd is not None and parts["ideator"].usd > 0  # claude-opus-5-5 is priced
    gpt5 = load_config(GRPO, ResearcherRunConfig, GPT5)
    assert all(p.usd is None for p in estimate_search_cost(gpt5, method="search").values())  # unpriced
    assert pricing_client(gpt5.ideator.llm, gpt5).backend.name == "mock"
    est, what = estimate_analysis(gpt5, Path("does-not-exist"))
    assert est.n_requests == 500 and est.usd is None and "500 planned search ideas" in what  # Table 4.2


def test_analyze_has_dry_run_and_yes() -> None:
    from typer.main import get_command

    cmd = get_command(app).commands["researcher"].commands["analyze"]  # type: ignore[attr-defined]
    opts = {o for p in cmd.params for o in p.opts}
    assert {"--dry-run", "--yes", "--config", "--set"} <= opts


def test_search_estimates_do_not_price_the_judge() -> None:
    # Only `analyze` calls the Table 4.2 judge; search / best-of-n / rl estimates must not include it.
    cfg = load_config(ROOT / "configs" / "researcher" / "toy_dev.yaml", ResearcherRunConfig)
    for method in ("search", "best_of_n", "rl"):
        assert not any("judge" in k for k in estimate_search_cost(cfg, method=method))
    assert "judge (Table 4.2)" in estimate_search_cost(cfg, include_judge=True)
