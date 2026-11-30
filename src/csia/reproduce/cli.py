"""``csia reproduce``: list, run and render the thesis' tables and figures."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from csia.reproduce.registry import ResultSpec

app = typer.Typer(
    no_args_is_help=True, help="Reproduce the thesis' tables and figures (docs/REPRODUCTION.md)."
)
console = Console()

ScaleOpt = Annotated[str, typer.Option("--scale", help="smoke | dev | paper")]


def _registry() -> dict[str, ResultSpec]:
    from csia.reproduce.registry import load_registry

    return load_registry()


@app.command("list")
def list_(module: Annotated[str | None, typer.Option(help="Only this module.")] = None) -> None:
    """List the results with their paper-scale hardware, time and cost."""
    table = Table("id", "result", "module", "scales", "paper hardware")
    for rid, spec in _registry().items():
        if module and spec.module != module:
            continue
        table.add_row(
            rid,
            f"{spec.label}: {spec.title}",
            spec.module,
            ", ".join(spec.scales),
            spec.scales["paper"].hardware,
        )
    console.print(table)


@app.command()
def show(result_id: Annotated[str, typer.Argument(help="e.g. fig2_2")]) -> None:
    """Commands, hardware, time and cost of one result at every scale."""
    from csia.reproduce.docs import detail_section

    spec = _registry().get(result_id)
    if spec is None:
        raise typer.BadParameter(f"unknown result {result_id!r} (see `csia reproduce list`)")
    console.print("\n".join(detail_section(spec)), markup=False)


@app.command()
def run(
    result_id: Annotated[str | None, typer.Argument(help="Result id (e.g. fig2_2); omit with --all.")] = None,
    scale: ScaleOpt = "smoke",
    all_: Annotated[bool, typer.Option("--all", help="Every result that has a plan at this scale.")] = False,
    module: Annotated[str | None, typer.Option(help="With --all: only this module.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Forward --dry-run: plans and costs only.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm paid API usage above the threshold.")] = False,
    render_only: Annotated[
        bool, typer.Option("--render-only", help="Do not run the steps; rebuild from existing runs.")
    ] = False,
) -> None:
    """Run a result's commands at a scale and render reports/<scale>/<id>.{md,json,png}."""
    from csia.reproduce.runner import reproduce

    registry = _registry()
    if all_ == (result_id is not None):
        raise typer.BadParameter("give a result id or --all (not both)")
    if all_:
        specs = [s for s in registry.values() if scale in s.scales and (module is None or s.module == module)]
    else:
        if result_id not in registry:
            raise typer.BadParameter(f"unknown result {result_id!r} (see `csia reproduce list`)")
        specs = [registry[result_id]]
    failures = 0
    for spec in specs:
        plan = spec.scales.get(scale)  # type: ignore[call-overload]
        if plan is None:
            raise typer.BadParameter(f"{spec.id} has no {scale} plan (available: {', '.join(spec.scales)})")
        console.rule(f"{spec.label} ({scale})")
        console.print(f"hardware: {plan.hardware}\ntime: {plan.time}\ncost: {plan.cost}", markup=False)
        out = reproduce(spec, scale, dry_run=dry_run, yes=yes, render_only=render_only, echo=console.print)
        if out is None:
            continue
        if out.ok:
            console.print(f"[green]ok[/green]: {', '.join(p.as_posix() for p in out.paths.values())}")
        else:
            failures += 1
            console.print(f"[red]not built[/red]: {out.reason}", markup=True)
    if failures and not all_:
        raise typer.Exit(code=1)
    if failures:
        console.print(f"{failures} of {len(specs)} results not built (see reports/{scale}/*.json)")


@app.command()
def docs(
    check: Annotated[bool, typer.Option("--check", help="Fail if anything is out of date.")] = False,
) -> None:
    """Regenerate docs/REPRODUCTION.md's tables and scripts/reproduce/*.sh from the registry."""
    from csia.reproduce.docs import expected_files, write_docs

    if check:
        stale = [
            p
            for p, text in expected_files().items()
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        for p in stale:
            console.print(f"out of date: {p.as_posix()}")
        if stale:
            raise typer.Exit(code=1)
        console.print("up to date")
        return
    for p in write_docs():
        console.print(f"wrote {p.as_posix()}")


@app.command()
def report(
    out: Annotated[Path, typer.Option(help="Output Markdown file.")] = Path("reports/dev_results.md"),
    preface: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Markdown inserted after the intro.")
    ] = None,
) -> None:
    """Gather every rendered result under reports/ into one Markdown report."""
    from csia.reproduce.report import build_report

    text = build_report(out.parent, preface=preface.read_text(encoding="utf-8") if preface else "")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    console.print(f"wrote {out.as_posix()}")
