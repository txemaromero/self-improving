"""``csia sbp …`` commands. Every command runs the pipeline up to a stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True, help="SBP: Synthetic Bootstrapped Pretraining (§3.2–3.6).")
console = Console()

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config.")]
SetOpt = Annotated[
    list[str] | None, typer.Option("--set", help="Override, e.g. --set pairing.threshold.alpha=0.8")
]
DryRunOpt = Annotated[bool, typer.Option("--dry-run", help="Show the plan, budgets and estimated cost only.")]
ResumeOpt = Annotated[bool, typer.Option("--resume/--no-resume", help="Skip stages already completed.")]
YesOpt = Annotated[bool, typer.Option("--yes", help="Confirm paid LLM-judge usage above the threshold.")]


def _run(
    config: Path,
    overrides: list[str],
    dry_run: bool,
    resume: bool,
    yes: bool,
    stop_after: str | None,
    appendix: bool = False,
) -> None:
    from csia.core.config import ConfigError, load_config
    from csia.core.llm import CostConfirmationRequired
    from csia.core.logging import setup_logging
    from csia.core.pipeline import render_plan
    from csia.core.run import prepare_run_dir, run_dir_for
    from csia.sbp.config import SBPRunConfig
    from csia.sbp.pipeline import build_pipeline, describe_plan

    setup_logging()
    try:
        cfg = load_config(config, SBPRunConfig, overrides)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    run_dir = run_dir_for(cfg, "sbp") if dry_run else prepare_run_dir(cfg, "sbp")
    try:
        res = build_pipeline(cfg, run_dir, yes=yes, appendix=appendix).run(
            resume=resume, dry_run=dry_run, stop_after=stop_after
        )
    except CostConfirmationRequired as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    console.print(render_plan(res.plan), markup=False)
    if dry_run:
        console.print(describe_plan(cfg), markup=False)
    elif appendix:
        for name in ("pair_bins", "random_pairs"):
            out = {k: v for k, v in res.outputs.get(name, {}).items() if k != "judge_usage"}
            console.print(f"[bold]{name}[/bold]")
            console.print_json(json.dumps(out, default=str))
    elif "report" in res.outputs:
        console.print(Path(res.outputs["report"]["report"]).read_text(encoding="utf-8"), markup=False)
    elif stop_after in res.outputs:
        console.print_json(json.dumps(res.outputs[stop_after], default=str))


def _command(name: str, stop_after: str | None, doc: str, *, appendix: bool = False) -> None:
    def cmd(
        config: ConfigOpt,
        set_: SetOpt = None,
        dry_run: DryRunOpt = False,
        resume: ResumeOpt = True,
        yes: YesOpt = False,
    ) -> None:
        _run(config, set_ or [], dry_run, resume, yes, stop_after, appendix)

    cmd.__doc__ = doc
    app.command(name)(cmd)


_command(
    "run", None, "Full pipeline: data → baseline/oracle → pairing → synthesizer → synthesis → SBP → report."
)
_command(
    "prep", "split", "Clean the pool (§3.4.1), train the BPE, sample D_pretrain / oracle / held-out sets."
)
_command(
    "tokenizer", "tokenizer", "Train the BPE tokenizer (49,152 tokens in the paper, §3.4.1) on the pool."
)
_command("pretrain", "oracle", "Pack the data and pretrain the repetition baseline and the oracle (§3.4.2).")
_command(
    "pair", "pairing", "Step 1: embeddings, sharded top-k search, α threshold, shingle dedup (Ap. B.1.1)."
)
_command("synth-tune", "synth_tune", "Step 2: synthesizer-tuning on D_ST with the loss on d2 only (Eq. 3.3).")
_command(
    "synthesize", "synthesize", "Mideval gate (Ap. B.2.3), then step 3: synthesis and repetition filter."
)
_command("joint", "sbp", "Joint training on real + synthetic data with matched compute (§3.4.2).")
_command("eval", "eval", "Perplexity and QA evaluation of every arm (§3.4.1).")
_command("analyze", None, "Synthetic-data analysis (Table 3.3, §3.5.2) and the final report.")
_command(
    "pair-analysis",
    None,
    "Full pipeline plus App. B.1.1 / B.1.3: the Fig. B.2 per-bin judge and the random-pairs ablation "
    "(Table B.1).",
    appendix=True,
)
