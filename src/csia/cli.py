"""Command-line interface: ``csia <module> <command> [--config X] [--set k=v] [--dry-run] [--resume]``.

Module sub-apps are added here as each phase lands (docs/ARCHITECTURE.md §8).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

# Reports contain non-ASCII text (→, ñ, §). On Windows, redirected output defaults to cp1252 and rich
# would crash on such characters; force UTF-8 (unencodable characters are replaced, never fatal).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import typer  # noqa: E402
import yaml  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from csia import __version__  # noqa: E402
from csia.core.config import ConfigError, apply_overrides, load_config, load_yaml_with_defaults  # noqa: E402

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Continually Self-Improving AI (csia).")
config_app = typer.Typer(no_args_is_help=True, help="Inspect configuration files.")
core_app = typer.Typer(no_args_is_help=True, help="Shared infrastructure utilities.")
app.add_typer(config_app, name="config")
app.add_typer(core_app, name="core")

# Module sub-apps (one per phase). Their commands import heavy dependencies lazily.
from csia.entigraph.cli import app as entigraph_app  # noqa: E402

app.add_typer(entigraph_app, name="entigraph")
from csia.s1.cli import app as s1_app  # noqa: E402

app.add_typer(s1_app, name="s1")
from csia.sbp.cli import app as sbp_app  # noqa: E402

app.add_typer(sbp_app, name="sbp")
from csia.researcher.cli import app as researcher_app  # noqa: E402

app.add_typer(researcher_app, name="researcher")
from csia.reproduce.cli import app as reproduce_app  # noqa: E402

app.add_typer(reproduce_app, name="reproduce")

console = Console()

ConfigOpt = Annotated[
    Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config file.")
]
SetOpt = Annotated[list[str] | None, typer.Option("--set", help="Override, e.g. --set train.optim.lr=1e-5")]
DryRunOpt = Annotated[
    bool, typer.Option("--dry-run", help="Show the plan and estimated cost without running.")
]
ResumeOpt = Annotated[bool, typer.Option("--resume/--no-resume", help="Resume from the latest checkpoint.")]


@app.command()
def version() -> None:
    """Print the csia version."""
    console.print(__version__)


@config_app.command("show")
def config_show(config: ConfigOpt, set_: SetOpt = None) -> None:
    """Print a config with its ``defaults:`` chain and overrides resolved (no schema validation)."""
    try:
        data = apply_overrides(load_yaml_with_defaults(config), set_ or [])
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


@core_app.command("train-tiny")
def core_train_tiny(
    config: ConfigOpt, set_: SetOpt = None, dry_run: DryRunOpt = False, resume: ResumeOpt = True
) -> None:
    """Train a tiny causal LM on a synthetic corpus (CPU) and report the loss curve."""
    from csia.core.demo import TinyLMConfig, run_tiny_lm
    from csia.core.logging import setup_logging

    setup_logging()
    try:
        cfg = load_config(config, TinyLMConfig, set_ or [])
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if dry_run:
        console.print(
            f"[bold]Plan[/bold]: {cfg.corpus.n_docs} synthetic docs, vocab {cfg.vocab_size}, "
            f"model {cfg.model.arch} d={cfg.model.d_model} L={cfg.model.n_layers}, "
            f"budget {cfg.train.budget.kind}={cfg.train.budget.value}. No paid APIs (cost $0)."
        )
        return
    summary = run_tiny_lm(cfg, resume=resume)
    console.print_json(json.dumps({k: v for k, v in summary.items() if k != "result"}, default=str))
    if not summary["loss_decreased"]:
        raise typer.Exit(code=1)


@core_app.command("verify-ids")
def core_verify_ids(
    file: Annotated[Path, typer.Option("--file", exists=True, dir_okay=False)] = Path(
        "configs/core/hf_ids.yaml"
    ),
) -> None:
    """Check that the Hugging Face ids in DECISIONS §4 exist (needs Hub access; see D-ENV-2)."""
    from csia.core.hub import check_ids, load_id_list

    results = check_ids(load_id_list(file))
    table = Table("type", "id", "exists", "license", "gated", "error")
    for r in results:
        table.add_row(
            r.repo_type,
            r.repo_id,
            "yes" if r.exists else "NO",
            str(r.license or ""),
            str(r.gated or ""),
            r.error or "",
        )
    console.print(table)
    if not all(r.exists for r in results):
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
