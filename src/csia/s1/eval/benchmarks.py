"""Evaluation sets of s1: AIME24, MATH500 and GPQA Diamond (§4.4.2, App. B.4.5 "Evaluation").

Dataset ids, splits and prompt templates follow the lm-evaluation-harness tasks shipped by the
authors in ``eval/lm-evaluation-harness`` of github.com/simplescaling/s1 (commit 77272c6), a fork of
EleutherAI's lm-evaluation-harness (Copyright (c) 2020 EleutherAI, MIT License):

* ``aime24_nofigures`` (``lm_eval/tasks/aime/aime24_nofigures.yaml``): ``simplescaling/aime24_nofigures``,
  split ``train``; the README says AIME24 numbers always use this variant. ``aime24_figures`` uses
  ``simplescaling/aime24_figures``.
* ``openai_math`` (``lm_eval/tasks/openai_math/openai_math.yaml``): ``simplescaling/openaimath``, split
  ``test`` (the 500 problems of Lightman et al.; ``HuggingFaceH4/MATH-500`` is an equivalent copy).
* ``gpqa_diamond_openai`` (``lm_eval/tasks/gpqa/openai/gpqa_diamond_openai.yaml``): ``Idavidrein/gpqa``,
  config ``gpqa_diamond``, split ``train`` (gated on the Hub).

Prompts are the ``QUERY_TEMPLATE`` strings of the tasks' ``utils.py``: the bare problem for AIME and
MATH, and the problem followed by ``A) … D)`` for GPQA. The choice shuffling of GPQA is ported from
``gpqa/openai/utils.py:process_docs`` (re-implemented, MIT). Because the Hub is unreachable from the
development machine (DECISIONS D-ENV-2), every loader also accepts a local JSONL/JSON file (``path=``)
holding the raw rows of the Hub dataset.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from csia.core.repro import derive_seed
from csia.s1.data.schema import EvalItem

log = logging.getLogger(__name__)

Row = dict[str, Any]

AIME24 = "aime24"
MATH500 = "math500"
GPQA_DIAMOND = "gpqa_diamond"

# --------------------------------------------------------------------------------------- templates
#: ``aime/utils.py`` and ``openai_math/utils.py``: QUERY_TEMPLATE = '{Question}'.
AIME_QUERY_TEMPLATE = "{Question}"
MATH_QUERY_TEMPLATE = "{Question}"
#: ``gpqa/openai/utils.py``: prompt shown to the model.
GPQA_QUERY_TEMPLATE = "{Question}\n\nA) {choice1}\nB) {choice2}\nC) {choice3}\nD) {choice4}"
#: ``gpqa/openai/utils.py``: the question as given to the answer-extraction LLM (``QUERY_TEMPLATE_API``).
GPQA_QUERY_TEMPLATE_API = (
    "{Question}\nAnswer Choices:\n(A) {choice1}\n(B) {choice2}\n(C) {choice3}\n(D) {choice4}"
)

#: Prompt suffixes of the official control experiments (env vars PROMPTTOKEN / PROMPTSTEP / PROMPTLONG /
#: PROMPTSHORT in the tasks' ``utils.py``; token-, step- and class-conditional control, §4.4).
CONTROL_SUFFIXES = {
    "tokens": "\n\nThink for up to {n} tokens.",
    "steps": "\n\nThink for up to {n} steps.",
    "long": (
        "\n\nAnswer after a long amount of thinking. If you feel like you are finished early, spend the extra "
        "time trying to double-check your work until you are absolutely sure that you have the correct answer."
    ),
    "short": "\n\nAnswer after a short amount of thinking. Do not spend excessive time double-checking your work.",
}


def control_suffix(kind: str | None, n: int | None = None) -> str:
    """Suffix appended to every question for a control experiment (``None`` = plain prompt)."""
    if kind is None:
        return ""
    if kind not in CONTROL_SUFFIXES:
        raise KeyError(f"unknown control {kind!r}; expected one of {sorted(CONTROL_SUFFIXES)}")
    if kind in ("tokens", "steps") and n is None:
        raise ValueError(f"control {kind!r} needs n")
    return CONTROL_SUFFIXES[kind].format(n=n)


# ------------------------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    hf_id: str
    config: str | None
    split: str
    expected_size: int  # App. B.4.5
    official_task: str


BENCHMARKS: dict[str, BenchmarkSpec] = {
    # "AIME24 has 30 problems ... All AIME answers are integers ranging from 000 to 999" (App. B.4.5)
    AIME24: BenchmarkSpec(
        AIME24, "simplescaling/aime24_nofigures", "default", "train", 30, "aime24_nofigures"
    ),
    # "the same 500 samples selected by OpenAI in prior work [Lightman et al., 2023]" (App. B.4.5)
    MATH500: BenchmarkSpec(MATH500, "simplescaling/openaimath", None, "test", 500, "openai_math"),
    # "GPQA Diamond ... consists of 198 PhD-level science questions" (App. B.4.5)
    GPQA_DIAMOND: BenchmarkSpec(
        GPQA_DIAMOND, "Idavidrein/gpqa", "gpqa_diamond", "train", 198, "gpqa_diamond_openai"
    ),
}
AIME24_FIGURES_ID = "simplescaling/aime24_figures"  # task aime24_figures
MATH500_ALT_ID = "HuggingFaceH4/MATH-500"  # same 500 problems, split "test"

_ALIASES = {
    "aime": AIME24,
    "aime24": AIME24,
    "aime24_nofigures": AIME24,
    "aime24_figures": AIME24,
    "aime_2024": AIME24,
    "math": MATH500,
    "math500": MATH500,
    "math-500": MATH500,
    "openai_math": MATH500,
    "gpqa": GPQA_DIAMOND,
    "gpqa_diamond": GPQA_DIAMOND,
    "gpqa-diamond": GPQA_DIAMOND,
    "gpqa_diamond_openai": GPQA_DIAMOND,
}


def canonical_benchmark(name: str) -> str:
    """``"aime24"``, ``"math500"`` or ``"gpqa_diamond"`` for a benchmark name or official task name."""
    key = name.strip().lower()
    if key not in _ALIASES:
        raise KeyError(f"unknown s1 benchmark {name!r}; expected one of {sorted(BENCHMARKS)}")
    return _ALIASES[key]


# -------------------------------------------------------------------------------------------- rows
def _read_rows(path: str | Path) -> list[Row]:
    from csia.s1.data.collect import read_local_rows

    return read_local_rows(path)


def _hub_rows(hf_id: str, config: str | None, split: str, cache_dir: str | Path | None) -> list[Row]:
    import datasets  # lazy

    kwargs: dict[str, Any] = {} if cache_dir is None else {"cache_dir": str(cache_dir)}
    try:
        ds = datasets.load_dataset(hf_id, config, split=split, **kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"could not load {hf_id} ({config or 'default'}/{split}) from the Hugging Face Hub ({exc}); "
            "pass path=<local JSONL with the raw rows> (DECISIONS D-ENV-2)"
        ) from exc
    return [dict(r) for r in ds]


def _get(row: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def _check_size(name: str, items: Sequence[EvalItem], expected: int, source: str) -> None:
    if len(items) != expected:
        log.warning("%s: %d items from %s (thesis: %d)", name, len(items), source, expected)


def normalize_aime_answer(answer: Any) -> str:
    """``"023"`` -> ``"23"`` (``gt = str(int(doc["answer"]))`` in aime/utils.py)."""
    s = str(answer).strip()
    return str(int(s)) if s.isdigit() else s


# ------------------------------------------------------------------------------------------ loaders
def load_aime24(
    *,
    path: str | Path | None = None,
    figures: bool = False,
    cache_dir: str | Path | None = None,
    control: str | None = None,
    control_n: int | None = None,
) -> list[EvalItem]:
    """AIME24 (30 problems). ``figures=True`` loads the ``aime24_figures`` variant."""
    spec = BENCHMARKS[AIME24]
    hf_id = AIME24_FIGURES_ID if figures else spec.hf_id
    rows = _read_rows(path) if path is not None else _hub_rows(hf_id, spec.config, spec.split, cache_dir)
    suffix = control_suffix(control, control_n)
    items: list[EvalItem] = []
    for i, row in enumerate(rows):
        # aime/utils.py process_docs: doc.get("problem", doc.get("question")); "Problem"/"Answer" cover
        # Maxwell-Jia/AIME_2024 (the older evaluation set named in the README).
        problem = _get(row, "problem", "question", "Problem", "Question")
        answer = _get(row, "answer", "orig_answer", "orig_orig_answer", "Answer")
        if problem is None or answer is None:
            raise KeyError(f"AIME24 row {i} needs problem/answer fields; columns are {sorted(row)}")
        rid = _get(row, "id", "ID", "unique_id", "url")
        items.append(
            EvalItem(
                id=str(rid) if rid is not None else f"aime24-{i:02d}",
                benchmark=AIME24,
                question=AIME_QUERY_TEMPLATE.format(Question=problem) + suffix,
                answer=normalize_aime_answer(answer),
                metadata={
                    "raw_question": str(problem),
                    "solution": _get(row, "solution", "orig_solution", "Solution"),
                    "dataset": str(path) if path is not None else hf_id,
                    "task": "aime24_figures" if figures else spec.official_task,
                },
            )
        )
    _check_size(AIME24, items, spec.expected_size, str(path or hf_id))
    return items


def load_math500(
    *,
    path: str | Path | None = None,
    hf_id: str | None = None,
    cache_dir: str | Path | None = None,
    control: str | None = None,
    control_n: int | None = None,
) -> list[EvalItem]:
    """MATH500 (Lightman et al. split). ``hf_id`` may be set to ``HuggingFaceH4/MATH-500``."""
    spec = BENCHMARKS[MATH500]
    dataset = hf_id or spec.hf_id
    rows = _read_rows(path) if path is not None else _hub_rows(dataset, spec.config, spec.split, cache_dir)
    suffix = control_suffix(control, control_n)
    items: list[EvalItem] = []
    for i, row in enumerate(rows):
        # openai_math/utils.py process_docs
        problem = _get(row, "problem", "orig_problem", "orig_orig_problem")
        answer = _get(row, "answer", "orig_answer", "orig_orig_answer")
        if problem is None or answer is None:
            raise KeyError(f"MATH500 row {i} needs problem/answer fields; columns are {sorted(row)}")
        rid = _get(row, "unique_id", "id")
        items.append(
            EvalItem(
                id=str(rid) if rid is not None else f"math500-{i:03d}",
                benchmark=MATH500,
                question=MATH_QUERY_TEMPLATE.format(Question=problem) + suffix,
                answer=str(answer),
                metadata={
                    "raw_question": str(problem),
                    "solution": _get(row, "solution", "orig_solution", "orig_orig_solution"),
                    "subject": row.get("subject"),
                    "level": row.get("level"),
                    "dataset": str(path) if path is not None else dataset,
                    "task": spec.official_task,
                },
            )
        )
    _check_size(MATH500, items, spec.expected_size, str(path or dataset))
    return items


ShuffleMode = Literal["sequential", "per_item"]


def shuffle_gpqa_choices(
    rows: Iterable[Mapping[str, Any]], *, seed: int = 0, mode: ShuffleMode = "sequential"
) -> list[tuple[list[str], str]]:
    """Shuffled options and gold letter per row, as ``gpqa/openai/utils.py:process_docs``.

    The official code calls ``random.shuffle`` on ``[Incorrect 1, Incorrect 2, Incorrect 3, Correct]``
    for each document in dataset order, using Python's global RNG that ``lm_eval.simple_evaluate``
    seeds with ``random_seed=0``. ``"sequential"`` reproduces that stream with ``random.Random(seed)``.
    The letters of an actual official run also depend on any other draw from the global RNG between
    seeding and task loading, and on the ``datasets`` map cache, so they cannot be guaranteed equal.
    ``"per_item"`` seeds each question independently (robust to subsetting and reordering).
    """
    rng = random.Random(seed)
    out: list[tuple[list[str], str]] = []
    for row in rows:
        correct = row["Correct Answer"]
        choices = [row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"], correct]
        if mode == "sequential":
            rng.shuffle(choices)
        elif mode == "per_item":
            key = row.get("Record ID") or row.get("Question")
            random.Random(derive_seed(seed, "gpqa", key)).shuffle(choices)
        else:
            raise ValueError(f"unknown shuffle mode {mode!r}")
        out.append((choices, chr(65 + choices.index(correct))))
    return out


def format_gpqa(question: str, choices: Sequence[str], *, api: bool = False) -> str:
    template = GPQA_QUERY_TEMPLATE_API if api else GPQA_QUERY_TEMPLATE
    return template.format(
        Question=question, choice1=choices[0], choice2=choices[1], choice3=choices[2], choice4=choices[3]
    )


def load_gpqa_diamond(
    *,
    path: str | Path | None = None,
    seed: int = 0,
    shuffle: ShuffleMode = "sequential",
    cache_dir: str | Path | None = None,
    control: str | None = None,
    control_n: int | None = None,
) -> list[EvalItem]:
    """GPQA Diamond (198 questions) with the official choice shuffling (``seed`` 0 = lm-eval default).

    Raw rows need ``Question``, ``Correct Answer`` and ``Incorrect Answer 1..3``; rows that are already
    shuffled (``choice1..choice4`` + ``answer`` letter, as after ``process_docs``) are used as given.
    """
    spec = BENCHMARKS[GPQA_DIAMOND]
    rows = _read_rows(path) if path is not None else _hub_rows(spec.hf_id, spec.config, spec.split, cache_dir)
    suffix = control_suffix(control, control_n)
    raw = [r for r in rows if not ("choice1" in r and "answer" in r)]
    for i, r in enumerate(raw):
        missing = [
            k
            for k in ("Question", "Correct Answer", *(f"Incorrect Answer {j}" for j in (1, 2, 3)))
            if k not in r
        ]
        if missing:
            raise KeyError(f"GPQA row {i} lacks {missing}; columns are {sorted(r)}")
    shuffled = iter(shuffle_gpqa_choices(raw, seed=seed, mode=shuffle))
    items: list[EvalItem] = []
    for i, row in enumerate(rows):
        if "choice1" in row and "answer" in row:
            choices = [str(row[f"choice{j}"]) for j in (1, 2, 3, 4)]
            letter = str(row["answer"]).strip().upper()
            shuffle_info: dict[str, Any] = {"preshuffled": True}
        else:
            choices, letter = next(shuffled)
            shuffle_info = {"shuffle_mode": shuffle, "shuffle_seed": seed}
        question = str(row.get("Question", row.get("question", "")))
        rid = _get(row, "Record ID", "id")
        items.append(
            EvalItem(
                id=str(rid) if rid is not None else f"gpqa-{i:03d}",
                benchmark=GPQA_DIAMOND,
                question=format_gpqa(question, choices) + suffix,
                answer=letter,
                metadata={
                    "raw_question": question,
                    "question_api": format_gpqa(question, choices, api=True),
                    "choices": list(choices),
                    "correct_answer": row.get("Correct Answer", choices[ord(letter) - 65]),
                    "domain": row.get("High-level domain"),
                    "subdomain": row.get("Subdomain"),
                    "dataset": str(path) if path is not None else f"{spec.hf_id}:{spec.config}",
                    "task": spec.official_task,
                    **shuffle_info,
                },
            )
        )
    _check_size(GPQA_DIAMOND, items, spec.expected_size, str(path or spec.hf_id))
    return items


def load_benchmark(
    name: str,
    *,
    path: str | Path | None = None,
    seed: int = 0,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> list[EvalItem]:
    """Dispatch to the loader of ``name`` (``aime24``, ``math500``, ``gpqa_diamond`` or an official task
    name). ``seed`` only affects GPQA (choice shuffling)."""
    canon = canonical_benchmark(name)
    if canon == AIME24:
        figures = kwargs.pop("figures", name.strip().lower() == "aime24_figures")
        return load_aime24(path=path, figures=figures, cache_dir=cache_dir, **kwargs)
    if canon == MATH500:
        return load_math500(path=path, cache_dir=cache_dir, **kwargs)
    return load_gpqa_diamond(path=path, seed=seed, cache_dir=cache_dir, **kwargs)


# -------------------------------------------------------------------------------------- synthetic
def synthetic_benchmark(
    n: int, seed: int = 0, *, kinds: Sequence[str] = (AIME24, GPQA_DIAMOND)
) -> list[EvalItem]:
    """``n`` tiny deterministic arithmetic items for smoke tests (no thesis counterpart).

    Item ``i`` is of kind ``kinds[i % len(kinds)]``: ``"aime24"`` items ask ``Compute (a * b) + c.`` with
    an integer answer in 0–999; ``"gpqa_diamond"`` items ask the same with four options in the GPQA
    layout and a letter answer. Every item has ``metadata["synthetic"] = True`` and a real benchmark
    name, so :func:`csia.s1.eval.grading.is_correct` scores it like the real benchmark.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    unknown = [k for k in kinds if k not in (AIME24, GPQA_DIAMOND)]
    if unknown or not kinds:
        raise ValueError(
            f"kinds must be a non-empty subset of ({AIME24!r}, {GPQA_DIAMOND!r}); got {list(kinds)}"
        )
    items: list[EvalItem] = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        rng = random.Random(derive_seed(seed, "s1-synthetic-benchmark", i))
        a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(0, 99)
        value = a * b + c  # <= 999
        problem = f"Compute ({a} * {b}) + {c}."
        meta: dict[str, Any] = {"synthetic": True, "a": a, "b": b, "c": c, "value": value}
        if kind == AIME24:
            items.append(
                EvalItem(
                    f"synthetic-aime24-{i:04d}",
                    AIME24,
                    AIME_QUERY_TEMPLATE.format(Question=problem),
                    str(value),
                    meta,
                )
            )
            continue
        distractors: list[int] = []
        while len(distractors) < 3:
            d = value + rng.choice([-1, 1]) * rng.randint(1, 20)
            if d >= 0 and d != value and d not in distractors:
                distractors.append(d)
        choices = [str(x) for x in [*distractors, value]]
        rng.shuffle(choices)
        letter = chr(65 + choices.index(str(value)))
        meta.update(
            {
                "raw_question": problem,
                "choices": choices,
                "question_api": format_gpqa(problem, choices, api=True),
            }
        )
        items.append(
            EvalItem(
                f"synthetic-gpqa_diamond-{i:04d}", GPQA_DIAMOND, format_gpqa(problem, choices), letter, meta
            )
        )
    return items


__all__ = [
    "AIME24",
    "AIME24_FIGURES_ID",
    "AIME_QUERY_TEMPLATE",
    "BENCHMARKS",
    "CONTROL_SUFFIXES",
    "GPQA_DIAMOND",
    "GPQA_QUERY_TEMPLATE",
    "GPQA_QUERY_TEMPLATE_API",
    "MATH500",
    "MATH500_ALT_ID",
    "MATH_QUERY_TEMPLATE",
    "BenchmarkSpec",
    "canonical_benchmark",
    "control_suffix",
    "format_gpqa",
    "load_aime24",
    "load_benchmark",
    "load_gpqa_diamond",
    "load_math500",
    "normalize_aime_answer",
    "shuffle_gpqa_choices",
    "synthetic_benchmark",
]
