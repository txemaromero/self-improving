"""Closed-book QA evaluation (§2.4.2, Ap. A.7.1).

Protocol: the fixed 5-shot chain-of-thought prompt (Ap. A.7.1) followed by the contextualised question;
``n_samples`` (= 64) samples per question; samples that do not end with ``A.``/``B.``/``C.``/``D.`` are
discarded, and **one valid sample is chosen uniformly at random** (not a majority vote).

Implementation details from the official code (``evaluation.py``, ``inference/llama.py``; Apache-2.0):
the question block ends with ``Thought process:``; generation stops on ``"Answer: X.\\n"`` strings and a
sample is valid iff it stopped on one (its text plus the stop string then ends with ``X.``); at most 300
new tokens; temperature 0.1 (DECISIONS D-EG-9).

Coursera Exam QA (§2.5.3) has several correct choices: stop strings cover every ordered subset of the
letters (official ``generate_all_answer_strings``) and a sample is correct iff its letter *set* equals the
answer set (DECISIONS D-EG-11).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import write_jsonl
from csia.core.eval import bootstrap_ci, random_valid_choice
from csia.core.infer import Generator, SamplingParams
from csia.core.repro import derive_seed
from csia.entigraph.data.schema import Article, Corpus, Question, format_name, uncapitalize_first
from csia.entigraph.synth.prompts import QUALITY_FEW_SHOT_COT_PROMPT

Task = Literal["quality", "coursera", "generic"]


class QAEvalConfig(StrictModel):
    n_samples: int = Field(default=64, gt=0)  # §2.4.2
    temperature: float = Field(default=0.1, ge=0)  # official evaluation.py default (D-EG-9)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_new_tokens: int = Field(default=300, gt=0)  # official evaluation.py
    batch_size: int = Field(default=4, gt=0)  # prompts per generate() call
    max_questions: int | None = Field(default=None, gt=0)
    split: Literal["test", "validation", "all"] = "test"
    seed: int = 0
    bootstrap_resamples: int = Field(default=10_000, gt=0)


def contextualize(article: Article, q: Question, task: Task) -> str:
    if task == "coursera":
        return (
            f'In the context of the lecture "{article.title}" from {format_name(article.author)}, '
            f"{uncapitalize_first(q.statement)} There may be more than one correct choice."
        )
    return article.contextualized(q)


def question_block(article: Article, q: Question, task: Task) -> str:
    """Official ``QuALITYQuestion.prompt(..., add_thought_process=True, sep_after_question='\\n')``."""
    return (
        f"### Question\n{contextualize(article, q, task)}\n### Choices\n{q.formatted_choices()}"
        "### Thought Process and Answer\nThought process:"
    )


def build_qa_prompt(article: Article, q: Question, task: Task = "quality") -> str:
    return QUALITY_FEW_SHOT_COT_PROMPT + question_block(article, q, task)


def answer_stop_strings(letters: str, multi: bool) -> tuple[str, ...]:
    if not multi:
        return tuple(f"Answer: {c}.\n" for c in letters)
    out = []
    # Official code: every ordered subset of "ABCD" (64 strings). With more options this grows
    # factorially, so beyond 4 letters only sorted subsets are used.
    pick = itertools.permutations if len(letters) <= 4 else itertools.combinations
    for r in range(1, len(letters) + 1):
        for perm in pick(letters, r):
            out.append(f"Answer: {''.join(perm)}.\n")
    return tuple(out)


def parse_stop(stop_string: str | None) -> frozenset[str] | None:
    """Letters of a matched ``"Answer: XY.\\n"`` stop string, or None (invalid sample)."""
    if not stop_string or not stop_string.startswith("Answer: "):
        return None
    letters = stop_string[len("Answer: ") :].strip().rstrip(".")
    return frozenset(letters) if letters.isalpha() else None


@dataclass
class QuestionResult:
    uid: str
    answer: str
    chosen: str | None
    correct: bool
    n_valid: int
    n_samples: int


@dataclass
class QAEvalResult:
    accuracy: float
    ci_low: float
    ci_high: float
    n_questions: int
    parse_error_rate: float  # fraction of samples without a valid final answer
    no_valid_rate: float  # fraction of questions with zero valid samples
    questions: list[QuestionResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("questions")
        return d


def select_questions(
    corpus: Corpus, cfg: QAEvalConfig, validation_fraction: float, split_seed: int
) -> list[tuple[Article, Question]]:
    pairs = corpus.questions()
    if cfg.split != "all":
        val, test = corpus.split_questions(validation_fraction, split_seed)
        keep = val if cfg.split == "validation" else test
        pairs = [(a, q) for a, q in pairs if q.uid in keep]
    if cfg.max_questions is not None:
        pairs = pairs[: cfg.max_questions]
    return pairs


def evaluate_prompts(
    generator: Generator,
    items: Sequence[tuple[Question, str]],
    cfg: QAEvalConfig,
    *,
    multi: bool = False,
    out_path: str | Path | None = None,
) -> QAEvalResult:
    """Sample, parse and score pre-built prompts (shared with open-book RAG evaluation)."""
    results: list[QuestionResult] = []
    total_samples = 0
    invalid_samples = 0
    for start in range(0, len(items), cfg.batch_size):
        chunk = items[start : start + cfg.batch_size]
        letters = "".join(sorted({c for q, _ in chunk for c in q.letters}))
        params = SamplingParams(
            n=cfg.n_samples,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            stop=answer_stop_strings(letters, multi),
            seed=derive_seed(cfg.seed, "qa-sampling", start),
        )
        outs = generator.generate([p for _, p in chunk], params)
        for (q, _), samples in zip(chunk, outs, strict=True):
            parsed = [parse_stop(s.stop_string) for s in samples]
            valid = ["".join(sorted(p)) for p in parsed if p is not None and p <= set(q.letters)]
            total_samples += len(samples)
            invalid_samples += len(samples) - len(valid)
            chosen = random_valid_choice(valid, seed=derive_seed(cfg.seed, "qa-choice", q.uid))
            correct = chosen is not None and set(chosen) == set(q.answer)
            results.append(QuestionResult(q.uid, q.answer, chosen, correct, len(valid), len(samples)))
    scores = [1.0 if r.correct else 0.0 for r in results]
    ci = bootstrap_ci(scores, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed) if scores else None
    res = QAEvalResult(
        accuracy=ci.estimate if ci else float("nan"),
        ci_low=ci.low if ci else float("nan"),
        ci_high=ci.high if ci else float("nan"),
        n_questions=len(results),
        parse_error_rate=invalid_samples / max(1, total_samples),
        no_valid_rate=sum(r.n_valid == 0 for r in results) / max(1, len(results)),
        questions=results,
    )
    if out_path is not None:
        write_jsonl(out_path, (asdict(r) for r in results))
    return res


def evaluate_closed_book_qa(
    generator: Generator,
    corpus: Corpus,
    cfg: QAEvalConfig,
    *,
    task: Task = "quality",
    validation_fraction: float = 0.1,
    split_seed: int = 0,
    out_path: str | Path | None = None,
) -> QAEvalResult:
    pairs = select_questions(corpus, cfg, validation_fraction, split_seed)
    items = [(q, build_qa_prompt(a, q, task)) for a, q in pairs]
    return evaluate_prompts(generator, items, cfg, multi=task == "coursera", out_path=out_path)
