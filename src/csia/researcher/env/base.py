"""Research environments (§4.2.1, Fig. 4.2).

"All methods in this chapter—best-of-N, evolutionary search, and RL—optimize env.value(idea)" (L2918):

* :meth:`ResearchEnv.context` is what the LM ideator sees (for AI research: the baseline codebase);
* :meth:`ResearchEnv.value` scores an idea by execution; ``None`` marks a failed execution (the thesis' worker
  "halts", L3019; RL gives such ideas reward 0, App. C.2.1). Higher is always better: accuracy for GRPO and
  1/loss for nanoGPT (L2959–2962, DECISIONS D-RES-2);
* :meth:`ResearchEnv.value_batch` is what the executor really implements: "given a batch of natural-language
  ideas, it returns the benchmark performance of each" (§4.2.2, L2995–2996).

An AI-research environment is a directory (``envs/<name>/``)::

    ENV.md            task description, part of context()
    resources.yaml    resources, metric, baseline, editable/protected lists, commands (:class:`EnvSpec`)
    editable/         the codebase the executor LLM sees and patches (includes run.sh, D-RES-8)
    protected/        eval.sh, the evaluator and validation data: never rendered, mounted read-only outside the
                      editable tree and hash-verified before evaluation

Execution protocol (implemented by :mod:`csia.researcher.executor`): the patched ``editable/`` is copied to
``<work>/code``; ``run`` executes there with ``OUTPUT_DIR=<work>/output``; then ``eval`` runs the protected
evaluator with ``CODE_DIR``, ``OUTPUT_DIR`` and ``RESULT_PATH`` set and must write ``RESULT_PATH`` as JSON with
the metric key; ``value = transform(metric)``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from csia.core.config import yaml_load
from csia.core.config.schema import StrictModel

ENVS_ROOT = Path(__file__).resolve().parents[1] / "envs"


class ResearchEnv(ABC):
    """Abstract interface of Fig. 4.2 (left)."""

    @abstractmethod
    def context(self) -> str:
        """Task description passed to the LM ideator."""

    @abstractmethod
    def value(self, idea: str) -> float | None:
        """Scalar measure of idea quality after execution (higher is better; ``None`` = failed)."""

    async def value_batch(self, ideas: Sequence[str]) -> list[float | None]:
        return [self.value(i) for i in ideas]


# --------------------------------------------------------------------------- spec
class ResourceSpec(StrictModel):
    """Per-run resources (App. C.2.1: 1 GPU per GRPO idea, 8 GPUs per nanoGPT idea)."""

    cpus: int = Field(default=1, gt=0)
    gpus: int = Field(default=0, ge=0)
    memory_gb: float = Field(default=4.0, gt=0)
    disk_gb: float = Field(default=2.0, gt=0)
    time_limit_s: int = Field(default=3600, gt=0)  # hard wall-clock limit of the run step
    eval_time_limit_s: int = Field(default=600, gt=0)  # hard wall-clock limit of the evaluation step
    network: bool = False  # the execution environment cannot install packages (L6012, D-RES-11)


class MetricSpec(StrictModel):
    key: str  # key of the evaluator's result JSON
    direction: Literal["max", "min"] = "max"
    # value(idea) is always maximised: identity for accuracies, 1/x for losses (nanoGPT, L2959–2962)
    value: Literal["identity", "reciprocal", "negate"] = "identity"

    def to_value(self, metric: float) -> float:
        if self.value == "identity":
            return float(metric)
        if self.value == "reciprocal":
            if metric <= 0:
                raise ValueError(f"metric {self.key}={metric} cannot be inverted")
            return 1.0 / float(metric)
        return -float(metric)

    def from_value(self, value: float) -> float:
        if self.value == "identity":
            return value
        if self.value == "reciprocal":
            return 1.0 / value
        return -value


class BaselineSpec(StrictModel):
    metric: float  # baseline metric (β = metric → value, Algorithm 1)
    source: str  # where the number comes from (thesis section, or "measured with this codebase")


class EnvSpec(StrictModel):
    name: str
    description: str = "ENV.md"
    resources: ResourceSpec = Field(default_factory=ResourceSpec)
    metric: MetricSpec
    baseline: BaselineSpec
    editable: list[str]  # glob patterns, relative to editable/, the executor may modify or create
    protected: list[str] = Field(default_factory=list)  # informative list of protected/ contents
    run: str = "bash run.sh"
    eval: str = 'bash "$PROTECTED_DIR/eval.sh"'
    image: str | None = None  # container image for Docker/Apptainer sandboxes
    # prepared data under $CSIA_ENV_DATA/<name>/: "public" (models, training data) is mounted read-only in run
    # and eval as DATA_DIR; "heldout" (validation data) only in eval, as HELDOUT_DIR (envs/README.md)
    data: list[Literal["public", "heldout"]] = Field(default_factory=list)
    render_exclude: list[str] = Field(default_factory=list)  # editable files not shown in context()

    @model_validator(mode="after")
    def _check(self) -> EnvSpec:
        if not self.editable:
            raise ValueError("an environment needs at least one editable file pattern")
        return self

    @property
    def beta(self) -> float:
        """Baseline performance β in value units (Algorithm 1)."""
        return self.metric.to_value(self.baseline.metric)


@dataclass(frozen=True)
class EnvDir:
    """An environment on disk plus its parsed spec."""

    root: Path
    spec: EnvSpec

    @property
    def editable_dir(self) -> Path:
        return self.root / "editable"

    @property
    def protected_dir(self) -> Path:
        return self.root / "protected"

    def description(self) -> str:
        return (self.root / self.spec.description).read_text(encoding="utf-8")

    def is_editable(self, rel_path: str) -> bool:
        return any(fnmatch.fnmatchcase(rel_path, pat) for pat in self.spec.editable)

    def protected_hashes(self) -> dict[str, str]:
        return hash_tree(self.protected_dir)


def load_env(name_or_path: str | Path) -> EnvDir:
    """``toy`` / ``grpo`` / ``nanogpt`` (packaged) or a path to an environment directory."""
    p = Path(name_or_path)
    root = p if p.is_dir() else ENVS_ROOT / str(name_or_path)
    spec_path = root / "resources.yaml"
    if not spec_path.exists():
        known = sorted(d.name for d in ENVS_ROOT.iterdir() if (d / "resources.yaml").exists())
        raise FileNotFoundError(f"no environment {name_or_path!r} (packaged: {known})")
    spec = EnvSpec.model_validate(yaml_load(spec_path.read_text(encoding="utf-8")))
    env = EnvDir(root.resolve(), spec)
    for d in (env.editable_dir, env.protected_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"environment {spec.name!r} lacks {d.name}/")
    return env


# --------------------------------------------------------------------------- files
def iter_files(root: Path) -> list[str]:
    """Relative POSIX paths of the regular files under ``root`` (sorted; caches excluded)."""
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and "__pycache__" not in rel.split("/"):
            out.append(rel)
    return out


def hash_tree(root: Path) -> dict[str, str]:
    return {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in iter_files(root)}


def tree_digest(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(hashes):
        h.update(f"{k}\0{hashes[k]}\n".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- rendering
FILE_HEADER = "===== FILE: {path} ====="
FILE_FOOTER = "===== END FILE ====="
_HEADER_RE = re.compile(r"^===== FILE: (.+?) =====$")
_LINE_RE = re.compile(r"^ *\d+\| ?(.*)$")


def is_text(data: bytes) -> bool:
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def render_codebase(
    root: Path,
    *,
    line_numbers: bool = True,
    exclude: Iterable[str] = (),
    files: Sequence[str] | None = None,
) -> str:
    """The codebase as the ideator and the executor see it.

    Line numbers are on by default: the thesis' ideas cite exact lines ("line 91", "lines 408–414"), which
    suggests the models saw them (DECISIONS D-RES-9). Binary files are listed but not shown.
    """
    excl = list(exclude)
    blocks = []
    for rel in files if files is not None else iter_files(root):
        if any(fnmatch.fnmatchcase(rel, pat) for pat in excl):
            continue
        data = (root / rel).read_bytes()
        blocks.append(FILE_HEADER.format(path=rel))
        if not is_text(data):
            blocks.append(f"[binary file, {len(data)} bytes]")
        else:
            lines = data.decode("utf-8").splitlines()
            width = max(4, len(str(len(lines))))
            if line_numbers:
                blocks.extend(f"{i:>{width}}| {line}" for i, line in enumerate(lines, 1))
            else:
                blocks.extend(lines)
        blocks.append(FILE_FOOTER)
    return "\n".join(blocks) + "\n"


def parse_rendered_codebase(text: str, *, line_numbers: bool = True) -> dict[str, str]:
    """Inverse of :func:`render_codebase` for text files (used by the mock executor and by tests)."""
    files: dict[str, str] = {}
    current: str | None = None
    lines: list[str] = []
    for raw in text.splitlines():
        m = _HEADER_RE.match(raw)
        if m:
            current, lines = m.group(1), []
            continue
        if raw == FILE_FOOTER and current is not None:
            files[current] = "\n".join(lines) + ("\n" if lines else "")
            current = None
            continue
        if current is not None:
            if line_numbers:
                lm = _LINE_RE.match(raw)
                lines.append(lm.group(1) if lm else raw)
            else:
                lines.append(raw)
    return files


def build_context(env: EnvDir, *, line_numbers: bool = True) -> str:
    """``context()`` of an AI-research environment: the task description plus the baseline codebase."""
    code = render_codebase(env.editable_dir, line_numbers=line_numbers, exclude=env.spec.render_exclude)
    return f"{env.description().rstrip()}\n\n## Baseline codebase\n\n{code}"
