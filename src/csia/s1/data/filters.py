"""Quality and difficulty filters for the 59K pool (App. B.4.2).

* **Quality** (→ 54,116 → 51,581): drop questions whose trace generation hit an API error, then those
  whose text shows formatting problems — "ASCII art diagrams, non-existent image references, or
  inconsistent question numbering". The patterns are configurable (the thesis gives no regexes).
* **Difficulty** (→ 24,496): Qwen2.5-7B-Instruct and Qwen2.5-32B-Instruct attempt every question; a judge
  (Claude 3.5 Sonnet in the thesis) grades each attempt against the reference with the App. B.4.4 prompt
  (final line ``Yes``/``No``); a question is removed if **either** model solves it. The same grader marks
  whether the teacher's own attempt is correct (``IsGeminiCorrect`` in Algorithm 2).
* **Thinking length** is measured in tokens of the Qwen2.5 tokenizer (configurable).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.eval import parse_yes_no
from csia.core.llm import LLMClient, LLMRequest
from csia.s1.data.schema import S1Example
from csia.s1.prompts import GRADING_SYSTEM, grading_user_message

log = logging.getLogger(__name__)

DEFAULT_FORMAT_PATTERNS: dict[str, str] = {
    # several consecutive lines made only of drawing characters
    "ascii_art": r"(?m)(?:^[ \t]*[|+\-_=*#/\\<>^v.:o0 ]{8,}[ \t]*$\n?){3,}",
    # images that the text-only model cannot see
    "image_reference": r"(?i)(!\[[^\]]*\]\([^)]*\)|<img\b|\.(?:png|jpe?g|gif|svg)\b|\[asy\]|"
    r"\b(?:shown|depicted|illustrated) (?:in|by) the (?:figure|diagram|image|picture)\b)",
}


class QualityConfig(StrictModel):
    patterns: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_FORMAT_PATTERNS))
    check_numbering: bool = True


@dataclass
class FilterStats:
    total: int
    api_errors: int
    format_flags: dict[str, int]
    kept: int


_ENUM = re.compile(r"(?m)^\s*(?:\(?(\d{1,2})[.)]|Question\s+(\d{1,2})\b)")


def inconsistent_numbering(text: str) -> bool:
    """Enumerated items that do not count 1, 2, 3, … (e.g. ``1. … 3. …``)."""
    nums = [int(a or b) for a, b in _ENUM.findall(text)]
    if len(nums) < 2:
        return False
    return nums != list(range(nums[0], nums[0] + len(nums))) or nums[0] not in (0, 1)


def quality_filter(examples: Sequence[S1Example], cfg: QualityConfig) -> tuple[list[S1Example], FilterStats]:
    compiled = {k: re.compile(v) for k, v in cfg.patterns.items()}
    counts = dict.fromkeys([*compiled, "numbering"], 0)
    api_errors = 0
    kept: list[S1Example] = []
    for ex in examples:
        if ex.teacher_error or not (ex.thinking or "").strip() or not (ex.attempt or "").strip():
            api_errors += 1
            continue
        flags = [k for k, rx in compiled.items() if rx.search(ex.question)]
        if cfg.check_numbering and inconsistent_numbering(ex.question):
            flags.append("numbering")
        for f in flags:
            counts[f] += 1
        ex.quality_flags = flags
        if not flags:
            kept.append(ex)
    return kept, FilterStats(len(examples), api_errors, counts, len(kept))


# --------------------------------------------------------------------------- grading (App. B.4.4)
async def grade(
    judge: LLMClient, problem: str, attempt: str, solution: str, *, retries: int = 3, tag: str = ""
) -> bool | None:
    """Judge verdict (True = correct). None if the judge never ends with a parseable Yes/No."""
    for i in range(retries):
        out = await judge.complete(
            LLMRequest.from_prompt(
                grading_user_message(problem, attempt, solution),
                system=GRADING_SYSTEM,
                sample_index=i,
                tag=tag or "s1/grading",
            )
        )
        verdict = parse_yes_no(out.text)
        if verdict is not None:
            return verdict
    return None


async def grade_teacher(judge: LLMClient, examples: Sequence[S1Example]) -> None:
    """Fills ``teacher_correct`` (IsGeminiCorrect). Questions without a reference stay ``None``."""

    async def one(ex: S1Example) -> None:
        if ex.teacher_correct is not None:  # already graded (e.g. released 59K: isgeminicorrect)
            return
        if ex.solution and ex.attempt:
            ex.teacher_correct = await grade(
                judge, ex.question, ex.attempt, ex.solution, tag="s1/grade-teacher"
            )

    await asyncio.gather(*(one(e) for e in examples))


async def attempt_and_grade(
    solvers: dict[str, LLMClient], judge: LLMClient, examples: Sequence[S1Example], *, max_tokens: int = 4096
) -> None:
    """Each solver model attempts each question; the judge grades; result in ``model_correct[name]``."""

    async def one(name: str, client: LLMClient, ex: S1Example) -> None:
        if ex.model_correct.get(name) is not None:  # already graded (e.g. released 59K: isqwen*correct)
            return
        if not ex.solution:
            ex.model_correct[name] = None
            return
        out = await client.complete(
            LLMRequest.from_prompt(
                ex.question, max_tokens=max_tokens, temperature=0.0, tag=f"s1/attempt-{name}"
            )
        )
        ex.model_correct[name] = await grade(
            judge, ex.question, out.text, ex.solution, tag=f"s1/grade-{name}"
        )

    await asyncio.gather(*(one(n, c, e) for n, c in solvers.items() for e in examples))


def difficulty_filter(examples: Sequence[S1Example], model_names: Sequence[str]) -> list[S1Example]:
    """Remove questions that ANY of the models solves (App. B.4.2). Ungraded attempts do not remove."""
    return [ex for ex in examples if not any(ex.model_correct.get(m) for m in model_names)]


def add_thinking_lengths(examples: Sequence[S1Example], count_tokens: Callable[[str], int]) -> None:
    for ex in examples:
        ex.thinking_length = count_tokens(ex.thinking or "")
