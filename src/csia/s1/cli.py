"""``csia s1 …`` commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(
    no_args_is_help=True, help="s1: sample-efficient reasoning and budget forcing (§3.1, §4.4)."
)
console = Console()

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config.")]
SetOpt = Annotated[list[str] | None, typer.Option("--set", help="Override, e.g. --set select.n=1000")]
DryRunOpt = Annotated[bool, typer.Option("--dry-run", help="Show the plan and estimated cost only.")]
ResumeOpt = Annotated[bool, typer.Option("--resume/--no-resume", help="Skip stages already completed.")]
YesOpt = Annotated[bool, typer.Option("--yes", help="Confirm paid API usage above the threshold.")]


def _run(
    config: Path, overrides: list[str], dry_run: bool, resume: bool, yes: bool, stop_after: str | None
) -> None:
    from csia.core.config import ConfigError, load_config
    from csia.core.llm import CostConfirmationRequired
    from csia.core.logging import setup_logging
    from csia.core.pipeline import render_plan
    from csia.core.run import prepare_run_dir, run_dir_for
    from csia.s1.config import S1RunConfig
    from csia.s1.pipeline import build_pipeline

    setup_logging()
    try:
        cfg = load_config(config, S1RunConfig, overrides)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    run_dir = run_dir_for(cfg, "s1") if dry_run else prepare_run_dir(cfg, "s1")
    try:
        res = build_pipeline(cfg, run_dir, yes=yes).run(resume=resume, dry_run=dry_run, stop_after=stop_after)
    except CostConfirmationRequired as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    console.print(render_plan(res.plan), markup=False)
    if not dry_run and "report" in res.outputs:
        console.print(Path(res.outputs["report"]["report"]).read_text(encoding="utf-8"), markup=False)
    elif not dry_run and stop_after in res.outputs:
        console.print_json(json.dumps(res.outputs[stop_after], default=str))


@app.command()
def run(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Full pipeline: 59K pool → filters → s1K (Algorithm 2) → SFT → budget-forcing evaluation → report."""
    _run(config, set_ or [], dry_run, resume, yes, None)


@app.command()
def collect(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Build the pool: sources (Table B.13), decontamination and teacher traces (App. B.4.1)."""
    _run(config, set_ or [], dry_run, resume, yes, "traces")


@app.command("select")
def select_(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Quality, difficulty and diversity filtering, then Algorithm 2 and the ablations (App. B.4.2–B.4.3)."""
    _run(config, set_ or [], dry_run, resume, yes, "overlap_check")


@app.command()
def train(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Supervised fine-tuning on the selected traces (App. B.4.5)."""
    _run(config, set_ or [], dry_run, resume, yes, "sft")


@app.command("eval")
def eval_(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Evaluate on AIME24 / MATH500 / GPQA Diamond with the configured budget settings and write the report."""
    _run(config, set_ or [], dry_run, resume, yes, None)


@app.command("budget-force")
def budget_force(
    model: Annotated[str, typer.Option(help="Model directory or Hub id.")],
    question: Annotated[str, typer.Option(help="Question to answer.")],
    max_thinking: Annotated[int | None, typer.Option(help="Maximum thinking tokens.")] = None,
    num_ignore: Annotated[
        int, typer.Option(help="Times to suppress the end of thinking (append 'Wait').")
    ] = 0,
    min_thinking: Annotated[int | None, typer.Option(help="Minimum thinking tokens.")] = None,
    max_answer: Annotated[int, typer.Option(help="Maximum answer tokens.")] = 2048,
    backend: Annotated[str, typer.Option(help="hf | vllm")] = "hf",
) -> None:
    """Budget forcing on a single question (§4.4.1), e.g. the "raspberry" example of the s1 paper."""
    from csia.s1.infer.budget_forcing import BudgetForcer, BudgetForcingConfig
    from csia.s1.prompts import chat_prefix

    if backend == "vllm":
        from csia.core.infer.vllm_backend import VLLMGenerator

        gen = VLLMGenerator(model)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from csia.core.infer import HFGenerator

        gen = HFGenerator(AutoModelForCausalLM.from_pretrained(model), AutoTokenizer.from_pretrained(model))  # type: ignore[assignment]
    cfg = BudgetForcingConfig(
        max_thinking_tokens=max_thinking,
        num_ignore=num_ignore,
        min_thinking_tokens=min_thinking,
        max_answer_tokens=max_answer,
    )
    s = BudgetForcer(gen, cfg).run([chat_prefix(question)])[0]
    console.print(s.text, markup=False)
    console.print(
        f"thinking tokens: {s.thinking_tokens}, 'Wait' insertions: {s.n_ignored}, forced exit: {s.forced_exit}"
    )
