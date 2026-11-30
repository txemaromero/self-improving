"""Records shared by the s1 data pipeline and evaluation.

``S1Example`` follows the column layout of the released s1 datasets (``simplescaling/s1K``,
``data_ablation_full59K``): question, solution, cot_type, source_type, metadata, thinking trajectory and
attempt, plus the features computed during selection (App. B.4.2).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def question_id(question: str) -> str:
    """Stable id from the normalised question text."""
    return hashlib.sha256(" ".join(question.split()).encode("utf-8")).hexdigest()[:16]


@dataclass
class S1Example:
    question: str
    solution: str | None
    source: str  # Table B.13 source name, e.g. "NuminaMATH", "AIME", "GPQA"
    cot_type: str = "math"  # math | science | crossword | coding (official ``cot_type``)
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    # teacher output (App. B.4.1)
    thinking: str | None = None
    attempt: str | None = None
    teacher_error: str | None = None  # API error while generating the trace
    # features (App. B.4.2)
    quality_flags: list[str] = field(default_factory=list)
    teacher_correct: bool | None = None  # IsGeminiCorrect in Algorithm 2
    model_correct: dict[str, bool | None] = field(default_factory=dict)  # Qwen2.5-7B/32B-Instruct grades
    domain: str | None = None  # MSC 2020 two-digit code
    thinking_length: int | None = None  # tokens, Qwen2.5 tokenizer in the thesis

    def __post_init__(self) -> None:
        if not self.id:
            self.id = question_id(self.question)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> S1Example:
        return cls(**d)


@dataclass(frozen=True)
class EvalItem:
    """One benchmark question (AIME24, MATH500, GPQA Diamond)."""

    id: str
    benchmark: str
    question: str  # fully formatted problem text shown to the model (choices included for GPQA)
    answer: str  # gold answer: integer string (AIME), LaTeX/expression (MATH), letter (GPQA)
    metadata: dict[str, Any] = field(default_factory=dict)


def save_examples(path: str | Path, examples: Iterable[S1Example]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_json(), ensure_ascii=False) + "\n")
            n += 1
    return n


def load_examples(path: str | Path) -> list[S1Example]:
    with Path(path).open(encoding="utf-8") as fh:
        return [S1Example.from_json(json.loads(line)) for line in fh if line.strip()]


def iter_examples(path: str | Path) -> Iterator[S1Example]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield S1Example.from_json(json.loads(line))
