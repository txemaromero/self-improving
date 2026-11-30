"""``csia researcher …`` commands.

* ``search`` — execution-guided evolutionary search (Algorithm 1), resumable per epoch;
* ``best-of-n`` — best-of-N (§4.3) and, with ``best_of_n.budgets``, the budget curve of Fig. 4.7;
* ``rl`` — RL from execution reward (App. C.2);
* ``analyze`` — classify ideas (Table 4.2) and write every report plus the trajectories JSONL;
* ``implement`` / ``schedule`` / ``work`` — the three executor services as separate loops (distributed mode).

Paid commands print their cost estimate with ``--dry-run`` and require ``--yes`` above
``cost.confirm_threshold_usd``.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True, help="Automated AI researcher with execution-guided search (Ch. 4).")
console = Console()

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config.")]
SetOpt = Annotated[list[str] | None, typer.Option("--set", help="Override, e.g. --set search.batch_size=80")]
EnvOpt = Annotated[str | None, typer.Option("--env", help="Environment (toy, grpo, nanogpt or a path).")]
DryRunOpt = Annotated[bool, typer.Option("--dry-run", help="Show the plan and the estimated cost only.")]
ResumeOpt = Annotated[bool, typer.Option("--resume/--no-resume", help="Resume (default) or start over.")]
YesOpt = Annotated[bool, typer.Option("--yes", help="Confirm paid API usage above the threshold.")]


def _load(config: Path, overrides: list[str], env: str | None) -> Any:
    from csia.core.config import ConfigError, load_config
    from csia.core.logging import setup_logging
    from csia.researcher.config import ResearcherRunConfig

    setup_logging()
    if env is not None:
        overrides = [*overrides, f"env={env}"]
    try:
        return load_config(config, ResearcherRunConfig, overrides)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _run_dir(cfg: Any, dry_run: bool) -> Path:
    from csia.core.run import prepare_run_dir, run_dir_for

    return Path(run_dir_for(cfg, "researcher") if dry_run else prepare_run_dir(cfg, "researcher"))


def _confirm(cfg: Any, method: str, yes: bool, dry_run: bool) -> None:
    from csia.core.llm import CostConfirmationRequired, confirm_cost
    from csia.researcher.runner import estimate_search_cost, total_cost

    parts = estimate_search_cost(cfg, method=method)
    for name, est in parts.items():
        console.print(f"  {name}: {est.render()}", markup=False)
    total = total_cost(parts)
    console.print(f"  total: {total.render()}", markup=False)
    if dry_run:
        return
    try:
        confirm_cost(total, cfg.cost.confirm_threshold_usd, yes)
    except CostConfirmationRequired as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc


def _fresh(path: Path, resume: bool) -> None:
    """``--no-resume`` keeps the previous results: the directory is renamed, never deleted."""
    if not resume and path.exists():
        backup = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.move(str(path), str(backup))
        console.print(f"previous results moved to {backup}", markup=False)


@app.command()
def search(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
    stop_after_epoch: Annotated[
        int | None, typer.Option(help="Stop after this epoch (resume later).")
    ] = None,
) -> None:
    """Execution-guided evolutionary search (Algorithm 1, §4.5.1) on the configured environment."""
    from csia.researcher.pipeline import run_search

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, dry_run)
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    _confirm(cfg, "search", yes, dry_run)
    if dry_run:
        return
    _fresh(run_dir / "search", resume)
    text = asyncio.run(run_search(cfg, run_dir, stop_after_epoch=stop_after_epoch))
    console.print(text, markup=False)


@app.command("best-of-n")
def best_of_n_cmd(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Best-of-N (§4.3): sample and execute N ideas; with best_of_n.budgets, the Fig. 4.7 budget curve."""
    from csia.researcher.pipeline import run_best_of_n

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, dry_run)
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    _confirm(cfg, "best_of_n", yes, dry_run)
    if dry_run:
        return
    _fresh(run_dir / "best_of_n", resume)
    console.print(asyncio.run(run_best_of_n(cfg, run_dir)), markup=False)


@app.command()
def rl(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """RL from execution reward (App. C.2): GRPO over the ideator, reward = value (0 on failure)."""
    from csia.researcher.pipeline import run_rl_experiment

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, dry_run)
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    _confirm(cfg, "rl", yes, dry_run)
    if dry_run:
        console.print(
            f"  rl: {cfg.rl.epochs} epochs × group {cfg.rl.group_size} executions ({cfg.rl.backend} policy)",
            markup=False,
        )
        return
    _fresh(run_dir / "rl", resume)
    console.print(asyncio.run(run_rl_experiment(cfg, run_dir)), markup=False)


@app.command()
def analyze(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    dry_run: DryRunOpt = False,
    yes: YesOpt = False,
) -> None:
    """Classify ideas (Table 4.2) and write reports/report.md and reports/trajectories.jsonl.

    No ``--resume``: the command has no stages, and the LLM response cache already makes a repeated
    classification of the same ideas free.
    """
    from csia.researcher.pipeline import estimate_analysis, run_analysis

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, dry_run)
    if dry_run:
        console.print(f"[bold]run dir[/bold]: {run_dir}")
        est, what = estimate_analysis(cfg, run_dir)
        console.print(f"  judge (Table 4.2), {what}: {est.render()}", markup=False)
        return
    console.print(asyncio.run(run_analysis(cfg, run_dir, yes=yes)), markup=False)


@app.command()
def baseline(config: ConfigOpt, set_: SetOpt = None, env: EnvOpt = None, dry_run: DryRunOpt = False) -> None:
    """Measure β: run and evaluate the unmodified codebase in the sandbox (no LLM; D-RES-26)."""
    from csia.researcher.measure import run_baseline

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, dry_run)
    if dry_run:
        console.print(f"[bold]run dir[/bold]: {run_dir}")
        console.print(
            f"  would run the unmodified `{cfg.env}` codebase in the {cfg.executor.sandbox.kind} sandbox and "
            "evaluate it; no LLM calls (cost $0)",
            markup=False,
        )
        return
    text, _ = asyncio.run(run_baseline(cfg, run_dir))
    console.print(text, markup=False)


@app.command("time-to-target")
def time_to_target_cmd(
    config: ConfigOpt,
    of: Annotated[str, typer.Option(help="baseline | best (the best search solution of this run directory)")],
    set_: SetOpt = None,
    env: EnvOpt = None,
    target: Annotated[float, typer.Option(help="Target validation loss (thesis L2957: 3.28).")] = 3.28,
    max_train_s: Annotated[float, typer.Option(help="Training cap lifted to this (N-7).")] = 3600.0,
    snapshot_every_s: Annotated[
        float, typer.Option(help="Snapshot period in training seconds (N-7).")
    ] = 30.0,
    dry_run: DryRunOpt = False,
) -> None:
    """Training minutes to the target loss of the baseline or best solution (Table 4.1; nanoGPT; D-RES-26)."""
    from csia.researcher.measure import best_search_record, time_to_target

    if of not in ("baseline", "best"):
        raise typer.BadParameter("--of must be baseline or best")
    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, dry_run)
    if dry_run:
        what = "the unmodified codebase"
        if of == "best":
            try:
                rec = best_search_record(run_dir)
                what = f"the best search idea (value {rec['value']:.6g}): {rec['idea'][:80]}"
            except ValueError as exc:
                what = f"the best search idea ({exc})"
        console.print(f"[bold]run dir[/bold]: {run_dir}")
        console.print(
            f"  would train {what} for up to {max_train_s:.0f} s of training time with snapshots every "
            f"{snapshot_every_s:.0f} s, then score snapshots against {target} in a second "
            f"{cfg.executor.sandbox.kind} sandbox; no LLM calls (cost $0)",
            markup=False,
        )
        return
    which: Literal["baseline", "best"] = "baseline" if of == "baseline" else "best"
    try:
        out = time_to_target(
            cfg, run_dir, of=which, target=target, max_train_s=max_train_s, snapshot_every_s=snapshot_every_s
        )
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps(out))


# --------------------------------------------------------------------------- distributed services
LoopOpt = Annotated[
    int | None, typer.Option(help="Stop after this many polls / jobs (default: run forever).")
]
IdleOpt = Annotated[bool, typer.Option("--until-idle", help="Stop at the first poll with nothing to do.")]


@app.command()
def implement(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    max_polls: LoopOpt = None,
    until_idle: IdleOpt = False,
) -> None:
    """Implementer service (§4.2.2): ideas/ → 10 diffs per idea, ≤ 2 self-revisions → pending/."""
    from csia.researcher.env.base import load_env
    from csia.researcher.executor.service import implement_loop
    from csia.researcher.runner import make_client

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, False)
    client = make_client(cfg.executor_llm_config(), cfg)
    n = asyncio.run(
        implement_loop(
            load_env(cfg.env),
            client,
            run_dir / "executor",
            cfg.executor,
            max_polls=max_polls,
            until_idle=until_idle,
        )
    )
    console.print(json.dumps({"implemented": n}))


@app.command()
def schedule(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    max_polls: LoopOpt = None,
    until_idle: IdleOpt = False,
) -> None:
    """Scheduler service (§4.2.2): pending/ → jobs for the configured runner (idempotent by content hash)."""
    from csia.researcher.executor.service import schedule_loop

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, False)
    n = schedule_loop(run_dir / "executor", cfg.executor, max_polls=max_polls, until_idle=until_idle)
    console.print(json.dumps({"scheduled": n}))


@app.command()
def work(
    config: ConfigOpt,
    set_: SetOpt = None,
    env: EnvOpt = None,
    max_jobs: LoopOpt = None,
    until_idle: IdleOpt = False,
) -> None:
    """Worker service (§4.2.2): run queued jobs in the sandbox and upload results/ (value None on failure)."""
    from csia.researcher.executor.service import work_loop

    cfg = _load(config, set_ or [], env)
    run_dir = _run_dir(cfg, False)
    n = work_loop(run_dir / "executor", cfg.executor, max_jobs=max_jobs, until_idle=until_idle)
    console.print(json.dumps({"executed": n}))
