"""``csia entigraph …`` commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console

if TYPE_CHECKING:
    from csia.entigraph.config import EntiGraphRunConfig

app = typer.Typer(no_args_is_help=True, help="Synthetic continued pretraining with EntiGraph (Ch. 2).")
console = Console()

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config.")]
SetOpt = Annotated[list[str] | None, typer.Option("--set", help="Override, e.g. --set cpt.optim.lr=1e-5")]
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
    from csia.entigraph.config import EntiGraphRunConfig
    from csia.entigraph.pipeline import build_pipeline

    setup_logging()
    try:
        cfg = load_config(config, EntiGraphRunConfig, overrides)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    run_dir = run_dir_for(cfg, "entigraph") if dry_run else prepare_run_dir(cfg, "entigraph")
    pipe = build_pipeline(cfg, run_dir, yes=yes)
    try:
        res = pipe.run(resume=resume, dry_run=dry_run, stop_after=stop_after)
    except CostConfirmationRequired as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    console.print(render_plan(res.plan), markup=False)
    if not dry_run and "report" in res.outputs:
        console.print(Path(res.outputs["report"]["report"]).read_text(encoding="utf-8"), markup=False)


@app.command()
def run(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Full pipeline: data → synth → CPT (+instruct) → evaluation → analysis → report."""
    _run(config, set_ or [], dry_run, resume, yes, None)


@app.command()
def synth(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Generate the synthetic corpus only (EntiGraph / Rephrase / QA SFT / raw / released)."""
    _run(config, set_ or [], dry_run, resume, yes, "synth")


@app.command()
def train(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Everything up to continued pretraining and (optional) instruction tuning."""
    _run(config, set_ or [], dry_run, resume, yes, "instruct")


@app.command("eval")
def eval_(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Evaluate (re-using finished stages) and write the report."""
    _run(config, set_ or [], dry_run, resume, yes, None)


@app.command()
def rag(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Open-book RAG evaluation (§2.6, Ap. A.4): forces ``eval.rag.enabled=true``."""
    _run(config, [*(set_ or []), "eval.rag.enabled=true"], dry_run, resume, yes, "eval_rag")


def _scale_dry_run(
    config: Path, cfg: EntiGraphRunConfig, overrides: list[str], resume: bool, yes: bool
) -> None:
    """Plan of ``csia entigraph scale``: synthesis stages with their cost, then the grid; runs nothing."""
    from csia.core.eval import load_references
    from csia.core.pipeline import render_plan
    from csia.core.run import run_dir_for
    from csia.entigraph.pipeline import REFERENCES, build_pipeline
    from csia.entigraph.scale import finished_points, render_scale_plan, scale_jobs, scale_plan

    run_dir = run_dir_for(cfg, "entigraph")
    res = build_pipeline(cfg, run_dir, yes=yes).run(resume=resume, dry_run=True, stop_after="synth")
    console.print(f"[bold]run dir[/bold]: {run_dir}")
    console.print(render_plan(res.plan), markup=False)
    finished = None
    marker = run_dir / "stages" / "synth" / "_SUCCESS"
    if resume and res.plan[-1].action == "skip" and marker.exists():
        corpus_dir = json.loads(marker.read_text(encoding="utf-8"))["outputs"]["corpus_dir"]
        jobs = scale_jobs(config, cfg, overrides, corpus_dir, resume=resume)
        finished = finished_points(jobs, run_dir / "scale_jobs")
    # Ap. A.2 (L4003-4004): 6090 tok/s for Llama 3 8B on one 8xH100 node; a reference, not a measurement
    tps = load_references(REFERENCES)["throughput/tokens_per_s_8xh100"].value
    console.print(f"[bold]grid[/bold] ({cfg.scale.runner} runner, {len(cfg.scale.grid_tokens)} points):")
    console.print(render_scale_plan(scale_plan(cfg), finished, tokens_per_s=tps), markup=False)
    console.print(
        f"  hours use the thesis throughput ({tps:,.0f} tok/s, Llama 3 8B on 8xH100, Ap. A.2), "
        "not a measurement of this machine",
        markup=False,
    )


@app.command()
def scale(
    config: ConfigOpt,
    set_: SetOpt = None,
    dry_run: DryRunOpt = False,
    resume: ResumeOpt = True,
    yes: YesOpt = False,
) -> None:
    """Scaling grid (Fig. 2.2): one CPT + evaluation per synthetic-corpus size."""
    from csia.core.config import ConfigError, load_config
    from csia.core.llm import CostConfirmationRequired
    from csia.core.logging import setup_logging
    from csia.core.run import prepare_run_dir
    from csia.entigraph.config import EntiGraphRunConfig
    from csia.entigraph.pipeline import build_pipeline
    from csia.entigraph.scale import run_scale

    setup_logging()
    overrides = set_ or []
    try:
        cfg = load_config(config, EntiGraphRunConfig, overrides)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if dry_run:
        _scale_dry_run(config, cfg, overrides, resume, yes)
        return
    run_dir = prepare_run_dir(cfg, "entigraph")
    try:
        res = build_pipeline(cfg, run_dir, yes=yes).run(resume=resume, stop_after="synth")
    except CostConfirmationRequired as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    corpus_dir = res.outputs["synth"]["corpus_dir"]
    rows = run_scale(config, cfg, overrides, corpus_dir, run_dir / "scale_jobs", resume=resume)
    out: dict[str, object] = {"rows": rows}
    ok = [r for r in rows if r.get("status") == "ok" and r.get("accuracy") is not None]
    if len(ok) >= 7:  # 7 free parameters in the 3-term mixture of exponentials (Ap. A.5.1)
        from csia.entigraph.theory import fit_mixture_exp

        fit = fit_mixture_exp([r["tokens"] / 1e6 for r in ok], [100 * r["accuracy"] for r in ok])
        out["mixture_exp_fit"] = {
            "a": fit.params.a,
            "b": list(fit.params.b),
            "r": list(fit.params.r),
            "rmse": fit.rmse,
            "x_unit": "millions of synthetic tokens",
        }
    else:
        out["mixture_exp_fit"] = f"not fitted: {len(ok)} completed points, 7 needed"
    (run_dir / "scale.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    console.print_json(json.dumps(out))


@app.command()
def theory(
    what: Annotated[str, typer.Argument(help="bounds | toy | fit")] = "bounds",
    v: Annotated[int, typer.Option("--V", help="Number of entities (Fig. A.3: 100).")] = 100,
    p: Annotated[float, typer.Option(help="Edge probability (Fig. A.3: 0.03).")] = 0.03,
    steps: Annotated[int, typer.Option(help="Toy-model steps (Fig. A.3: 100,000).")] = 100_000,
    eps: Annotated[float, typer.Option(help="ε in Theorem 1.")] = 0.1,
    bfs_graph: Annotated[
        str, typer.Option(help="M0 (thesis text) | current (reproduces Fig. A.3; D-EG-12)")
    ] = "M0",
    points: Annotated[
        Path | None, typer.Option(help="JSON [[tokens_in_millions, accuracy_%], ...] for 'fit'.")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Write the full result as JSON here.")] = None,
) -> None:
    """Theory of §2.7 / Ap. A.5: Theorem 1 bounds, toy-model simulation (Fig. A.3), mixture-of-exp fit."""
    import numpy as np

    from csia.entigraph import theory as th

    result: dict[str, object]
    if what == "bounds":
        lam = p * v
        ts = np.unique(np.geomspace(1, steps, 12).astype(int))
        b = th.bounds(ts, v, p, eps)
        result = {
            "V": v,
            "p": p,
            "lambda": lam,
            "rho": th.extinction_probability(lam),
            "C_lambda": th.C_lambda(lam),
            "C_LB": th.C_LB(v),
            "C_UB": th.C_UB(v, lam, eps),
            "t": ts.tolist(),
            "lower": np.asarray(b.lower).tolist(),
            "upper": np.asarray(b.upper).tolist(),
        }
    elif what == "toy":
        sim = th.simulate(v, p, steps, bfs_graph=bfs_graph)  # type: ignore[arg-type]
        idx = np.unique(np.geomspace(1, len(sim.t), 12).astype(int) - 1)
        result = {
            "V": v,
            "p": p,
            "steps": steps,
            "bfs_graph": bfs_graph,
            "plateau": sim.plateau,
            "t": np.asarray(sim.t)[idx].tolist(),
            "mean": np.asarray(sim.mean)[idx].tolist(),
        }
    elif what == "fit":
        if points is None:
            raise typer.BadParameter(
                "'fit' needs --points (e.g. tokens/accuracy from `csia entigraph scale`)"
            )
        xy = np.asarray(json.loads(points.read_text(encoding="utf-8")), dtype=float)
        fit = th.fit_mixture_exp(xy[:, 0], xy[:, 1])
        result = {
            "fit": {"a": fit.params.a, "b": list(fit.params.b), "r": list(fit.params.r), "rmse": fit.rmse},
            "reference_thesis_fit": {
                "a": th.THESIS_FIT.a,
                "b": list(th.THESIS_FIT.b),
                "r": list(th.THESIS_FIT.r),
                "source": th.THESIS_FIT_SOURCE,
            },
        }
    else:
        raise typer.BadParameter("what must be one of: bounds, toy, fit")
    text = json.dumps(result, indent=2, default=lambda o: np.asarray(o).tolist())  # numpy scalars/arrays
    if out is not None:
        out.write_text(text, encoding="utf-8")
    console.print_json(text)


@app.command("factuality-score")
def factuality_score(csv_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Score an annotated factuality CSV (§2.5.2): proportion subjective and factuality rate, 95% CIs."""
    from dataclasses import asdict

    from csia.entigraph.analysis import score_annotations

    console.print_json(json.dumps(asdict(score_annotations(csv_path))))
