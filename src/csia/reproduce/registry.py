"""The registry of reproducible results: one YAML file per module under ``results/``.

Each entry says which ``csia`` commands produce a table or figure at each scale, what hardware, time and
API cost that takes, and where the numbers come from. The ``time`` and ``cost`` texts cite the thesis
(``Ap. A.2, L4003``) or state their basis (``estimate: 6·N·D at 40 % MFU``, DECISIONS D-REP-2): an
estimate is never presented as a measurement.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from csia.core.config.loader import yaml_load
from csia.core.config.schema import StrictModel

RESULTS_DIR = Path(__file__).parent / "results"
MODULES = ("entigraph", "s1", "sbp", "researcher")
SCALES = ("smoke", "dev", "paper")
ScaleName = Literal["smoke", "dev", "paper"]
ID_RE = re.compile(r"^(fig|tab)[0-9A-C]+_[0-9]+$")  # fig2_2, tabB_11, figC_1
PLACEHOLDERS = ("{work}",)  # per-result working directory: artifacts/reproduce/<scale>/<id>


class Step(StrictModel):
    """One ``csia`` invocation: ``argv`` is everything after ``csia`` (``{work}`` is substituted)."""

    argv: list[str] = Field(min_length=2)
    dry_run: bool = True  # the command accepts --dry-run (otherwise a dry run only prints it)
    # The command accepts --yes (forwarded when the user confirms paid usage). Not named `yes`: YAML 1.1
    # reads that key as a boolean.
    confirm: bool = True
    produces_run_dir: bool = True  # the step has a -c config whose run directory the extractor reads

    @field_validator("argv")
    @classmethod
    def _known_module(cls, v: list[str]) -> list[str]:
        if v[0] not in (*MODULES, "core"):
            raise ValueError(f"argv must start with a csia module, got {v[0]!r}")
        return v

    @property
    def module(self) -> str:
        return self.argv[0]

    @property
    def config(self) -> str | None:
        for flag in ("-c", "--config"):
            if flag in self.argv:
                return self.argv[self.argv.index(flag) + 1]
        return None

    @property
    def overrides(self) -> list[str]:
        out = [self.argv[i + 1] for i, a in enumerate(self.argv[:-1]) if a == "--set"]
        if "--env" in self.argv:  # researcher: --env X is the override env=X (researcher/cli.py)
            out.append(f"env={self.argv[self.argv.index('--env') + 1]}")
        return out

    def render(self, work: str) -> list[str]:
        return [a.replace("{work}", work) for a in self.argv]

    def shell(self) -> str:
        return " ".join(["csia", *(f'"{a}"' if " " in a else a for a in self.argv)])


class ScalePlan(StrictModel):
    """How to obtain the result at one scale."""

    steps: list[Step] = Field(min_length=1)
    hardware: str  # e.g. "8×H100 (Ap. A.2)" or "CPU"
    time: str  # cited or estimated, with its basis
    cost: str  # paid-API cost: "$0 (MockLLM)", cited, or estimated with its basis
    notes: str = ""


class ResultSpec(StrictModel):
    """A table or figure of the thesis and how to reproduce it."""

    id: str
    title: str  # Spanish (it goes into docs/REPRODUCTION.md)
    source: str  # thesis citation: caption, section and pdftotext line, e.g. "Fig. 2.2 (L1396), §2.4.2"
    module: Literal["entigraph", "s1", "sbp", "researcher"]
    scales: dict[ScaleName, ScalePlan]
    notes: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not ID_RE.match(v):
            raise ValueError(f"result id {v!r} must look like fig2_2 / tabB_11")
        return v

    @model_validator(mode="after")
    def _paper_scale(self) -> ResultSpec:
        if "paper" not in self.scales:
            raise ValueError(f"{self.id}: every result documents its paper-scale plan")
        for scale, plan in self.scales.items():
            for st in plan.steps:
                if st.module not in (self.module, "core"):
                    raise ValueError(f"{self.id}/{scale}: step {st.argv[:2]} is not in module {self.module}")
        return self

    @property
    def kind(self) -> Literal["figure", "table"]:
        return "figure" if self.id.startswith("fig") else "table"

    @property
    def label(self) -> str:
        """``fig2_2`` → ``Fig. 2.2``; ``tabB_11`` → ``Tabla B.11``."""
        num = self.id[3:].replace("_", ".")
        return f"Fig. {num}" if self.kind == "figure" else f"Tabla {num}"


def _sort_key(spec: ResultSpec) -> tuple[int, int, str, int]:
    chapter = spec.id[3:].split("_")[0]
    number = int(spec.id.split("_")[1])
    main = 0 if chapter.isdigit() else 1  # chapters before appendices
    return (main, int(chapter) if chapter.isdigit() else ord(chapter), spec.kind, number)


@cache
def load_registry(results_dir: Path = RESULTS_DIR) -> dict[str, ResultSpec]:
    """All results, ordered as in the thesis (chapters, then appendices; figures before tables)."""
    specs: list[ResultSpec] = []
    for path in sorted(results_dir.glob("*.yaml")):
        data = yaml_load(path.read_text(encoding="utf-8")) or {}
        for rid, body in data.items():
            spec = ResultSpec.model_validate({"id": rid, **body})
            if spec.module != path.stem:
                raise ValueError(f"{path.name}: {rid} belongs to module {spec.module}")
            specs.append(spec)
    ids = [s.id for s in specs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate result ids: {sorted(dupes)}")
    return {s.id: s for s in sorted(specs, key=_sort_key)}
