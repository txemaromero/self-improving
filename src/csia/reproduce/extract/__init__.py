"""Extractors: one function per result id, rebuilding the table or figure from the run directories.

An extractor receives a :class:`Context` (the result, the scale, the steps that ran and their run
directories) and returns a :class:`~csia.reproduce.render.Rendered`, or raises
:class:`~csia.reproduce.render.NotAvailable` when those runs do not contain what the result needs. It only
reads files; it never trains, samples or calls an LLM.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from csia.core.eval.references import ReferenceValue, load_references
from csia.reproduce.registry import MODULES, ResultSpec, Step
from csia.reproduce.render import NotAvailable, Rendered

CONFIG_CLASSES = {
    "entigraph": ("csia.entigraph.config", "EntiGraphRunConfig"),
    "s1": ("csia.s1.config", "S1RunConfig"),
    "sbp": ("csia.sbp.config", "SBPRunConfig"),
    "researcher": ("csia.researcher.config", "ResearcherRunConfig"),
}

Extractor = Callable[["Context"], Rendered]
EXTRACTORS: dict[str, Extractor] = {}


def extractor(result_id: str) -> Callable[[Extractor], Extractor]:
    """Register ``fn`` as the extractor of ``result_id``."""

    def deco(fn: Extractor) -> Extractor:
        if result_id in EXTRACTORS:
            raise ValueError(f"two extractors for {result_id}")
        EXTRACTORS[result_id] = fn
        return fn

    return deco


def load_extractors() -> dict[str, Extractor]:
    for module in MODULES:
        importlib.import_module(f"csia.reproduce.extract.{module}")
    return EXTRACTORS


def run_dir_of(step: Step, *, cwd: Path = Path()) -> Path:
    """The run directory a ``-c`` step writes to (same rule as the module CLIs: csia.core.run)."""
    from csia.core.config import load_config
    from csia.core.run import run_dir_for

    if step.config is None:
        raise NotAvailable(f"step {step.shell()} has no --config")
    mod_name, cls_name = CONFIG_CLASSES[step.module]
    schema = getattr(importlib.import_module(mod_name), cls_name)
    cfg = load_config(cwd / step.config, schema, step.overrides)
    path = run_dir_for(cfg, step.module)
    return path if path.is_absolute() else cwd / path


@cache
def references(module: str) -> dict[str, ReferenceValue]:
    path = Path(importlib.import_module(f"csia.{module}").__file__ or "").parent / "references.yaml"
    return load_references(path)


@dataclass
class Context:
    spec: ResultSpec
    scale: str
    steps: list[Step]
    work: Path  # artifacts/reproduce/<scale>/<id>: where {work} steps wrote their files
    cwd: Path = Path()

    def run_dir(self, i: int = 0) -> Path:
        """Run directory of step ``i`` (it must exist: the step ran)."""
        path = run_dir_of(self.steps[i], cwd=self.cwd)
        if not path.exists():
            raise NotAvailable(f"run directory {path.as_posix()} does not exist: run the steps first")
        return path

    def run_dirs(self, command: str | None = None) -> list[Path]:
        """Run directories of every step (optionally only ``<module> <command>`` steps)."""
        return [
            self.run_dir(i)
            for i, st in enumerate(self.steps)
            if st.produces_run_dir and (command is None or st.argv[1] == command)
        ]

    def ref(self, key: str, module: str | None = None) -> ReferenceValue:
        refs = references(module or self.spec.module)
        if key not in refs:
            raise KeyError(f"reference {key!r} not in csia/{module or self.spec.module}/references.yaml")
        return refs[key]

    def refs(self, prefix: str, module: str | None = None) -> dict[str, ReferenceValue]:
        return {k: v for k, v in references(module or self.spec.module).items() if k.startswith(prefix)}


def read_json(path: Path) -> Any:
    if not path.exists():
        raise NotAvailable(f"{path.as_posix()} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def summary(run_dir: Path) -> dict[str, Any]:
    """``reports/summary.json`` of a module pipeline run."""
    data = read_json(run_dir / "reports" / "summary.json")
    if not isinstance(data, dict):
        raise NotAvailable(f"{run_dir.as_posix()}/reports/summary.json is not an object")
    return data


def dig(data: Any, *keys: str | int) -> Any:
    """``data[k1][k2]…`` or :class:`NotAvailable` naming the missing key."""
    cur = data
    for k in keys:
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError) as exc:
            raise NotAvailable(f"missing {'/'.join(map(str, keys))} (at {k!r})") from exc
    return cur
