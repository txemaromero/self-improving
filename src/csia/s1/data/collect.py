"""Loaders for the 16 sources of the s1 59K question pool (App. B.4.1, Table B.13).

Each loader reads the raw rows of one source and maps them to :class:`S1Example` with the field
mappings and filters of the official collection script. The loaders are ports of
``data/collect_data.py``, ``data/add_aime.py`` and ``data/fix_gpqa.py`` of
github.com/simplescaling/s1 (commit 77272c6), Copyright the s1 authors, Apache License 2.0
(DECISIONS §2). Re-implemented; the quirks of the official mappings are kept on purpose so that the
questions match the released datasets (they are pointed out in comments).

Raw rows come either from the Hugging Face Hub (``datasets.load_dataset``, imported lazily) or from a
local JSON/JSONL file per source (``local_files={"AIME": "aime.jsonl"}``), because huggingface.co is
unreachable from the development machine (DECISIONS D-ENV-2). A local file holds the raw rows in the
Hub format of that source. For multi-subset sources (several configs, splits or versions) each row may
carry ``_subset`` (the subset key, e.g. ``"lsat_ar"`` or ``"release_v2"``) and ``_split``; rows without
``_subset`` belong to the first subset of the source.

The expected counts are those of Table B.13, which are measured *after* decontamination against the
evaluation sets and deduplication (App. B.4.1); raw loader counts are expected to be somewhat larger.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.s1.data.schema import S1Example

log = logging.getLogger(__name__)

Row = dict[str, Any]

#: Total of Table B.13 ("All 59K questions", App. B.4.4).
TABLE_B13_TOTAL = 59_029

#: AIME problems used for training stop at 2021: AIME24 is the evaluation set and AIME 2022–2023 the
#: development set (Table B.13 caption, DECISIONS D-S1-12). The official ``add_aime.py`` keeps
#: ``year <= 2022``; the thesis takes precedence (the official decontamination against
#: AI-MO/aimo-validation-aime, AIME 2022–2024, would drop the 2022 problems anyway).
AIME_MAX_TRAIN_YEAR = 2021

#: Official seed of the per-source subsampling (``ds.shuffle(seed=42)`` in collect_data.py).
OFFICIAL_SELECTION_SEED = 42


# --------------------------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class HFSubset:
    """One Hub dataset/config/version read by a source loader."""

    path: str
    config: str | None = None
    splits: tuple[str, ...] = ("train",)
    version_tag: str | None = None  # dataset-script kwarg (LiveCodeBench)
    label: str = ""  # key used by local files (``_subset``); defaults to config/version/path

    @property
    def key(self) -> str:
        return self.label or self.config or self.version_tag or self.path


RowsFn = Callable[[HFSubset], Iterator[Row]]
Converter = Callable[..., Iterator[S1Example]]


@dataclass(frozen=True)
class SourceSpec:
    """A Table B.13 source: where its raw rows live and how they map to :class:`S1Example`."""

    name: str  # Table B.13 name, stored in ``S1Example.source``
    expected_count: int  # Table B.13
    description: str  # Table B.13 "Description" column
    subsets: tuple[HFSubset, ...]
    convert: Converter = field(repr=False)
    official: str  # official loader, for provenance
    select_n: int | None = None  # official subsample size (DS_TO_SELECTION in collect_data.py)
    public_raw: bool = True  # False: the thesis says the raw data is not public
    gated: bool = False  # Hub dataset requires accepting terms (GPQA)

    @property
    def hf_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.path for s in self.subsets))


# ------------------------------------------------------------------------------------------- helpers
def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return str(value)


def _example(
    source: str,
    question: str,
    solution: Any,
    cot_type: str,
    source_type: str,
    rest: Mapping[str, Any],
    **extra_meta: Any,
) -> S1Example:
    """Build an example; ``rest`` is what the official code stores as ``metadata=str(x)``."""
    meta = {str(k): _jsonable(v) for k, v in rest.items() if not str(k).startswith("_")}
    meta.update({k: _jsonable(v) for k, v in extra_meta.items()})
    meta["source_type"] = source_type  # official ``source_type`` column, kept verbatim
    sol = None if solution is None else (solution if isinstance(solution, str) else str(solution))
    return S1Example(question=question, solution=sol, source=source, cot_type=cot_type, metadata=meta)


def _pop(row: Row, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in row:
            return row.pop(k)
    return default


def _require(row: Row, key: str, source: str) -> Any:
    if key not in row:
        raise KeyError(f"{source}: raw row has no {key!r} field; columns are {sorted(row)}")
    return row.pop(key)


def _shuffled_indices(n: int, seed: int) -> list[int]:
    """Row order of ``datasets.Dataset.shuffle(seed=seed)`` (``np.random.default_rng(seed).permutation``)."""
    import numpy as np

    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def _first_n_shuffled(
    examples: list[S1Example], n: int, seed: int = OFFICIAL_SELECTION_SEED
) -> list[S1Example]:
    """``ds.shuffle(seed=42).select(range(n))`` (collect_data.py, main loop)."""
    if len(examples) <= n:
        return examples
    return [examples[i] for i in _shuffled_indices(len(examples), seed)[:n]]


# ----------------------------------------------------------------------------------- source loaders
def _load_numinamath(
    spec: SourceSpec,
    rows: RowsFn,
    *,
    keep_sources: Sequence[str] = ("aops_forum",),
    use_keep_list: bool = True,
) -> Iterator[S1Example]:
    """``load_numinamath``: every ``aops_forum`` problem plus the problems listed in
    ``simplescaling/numinamath_500`` (official "TMP" filter). The hard-coded ``TMP_QUESTIONS_TO_KEEP``
    list of collect_data.py is not reproduced (it force-keeps a few dozen questions)."""
    main, keep_subset = spec.subsets
    keep: set[str] = set()
    if use_keep_list:
        keep = {str(r.get("problem", r.get("question", ""))) for r in rows(keep_subset)}
    kept_other: list[S1Example] = []
    kept_main: list[S1Example] = []
    for row in rows(main):
        src = str(row.get("source", ""))
        is_main = src in keep_sources
        if not is_main and str(row.get("problem")) not in keep:
            continue
        question = _require(row, "problem", spec.name)
        solution = _pop(row, "solution")
        ex = _example(spec.name, question, solution, "math", "AI-MO/NuminaMath-CoT/" + src, row)
        (kept_main if is_main else kept_other).append(ex)
    # official order: concatenate_datasets([filtered non-aops, aops])
    yield from kept_other
    yield from kept_main


def _load_math(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_math``: the 12K PRM800K training problems of ``simplescaling/openaimath``."""
    for row in rows(spec.subsets[0]):
        question = _require(row, "problem", spec.name)
        solution = _pop(row, "solution")
        source_type = "simplescaling/openaimath/" + str(row.get("subject", ""))
        yield _example(spec.name, question, solution, "math", source_type, row)


_OLYMPIC_ARENA_DOMAIN = {"Math": "math", "CS": "coding"}  # anything else -> "science"


def _load_olympic_arena(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_olympic_arena``: 7 subject configs, test then val splits, English text-only questions."""
    # official order: all test splits (config order), then all val splits
    by_split: dict[str, list[S1Example]] = {"test": [], "val": []}
    for sub in spec.subsets:
        for row in rows(sub):
            split = str(row.get("_split", "test"))
            if row.get("language") != "EN" or row.get("modality") != "text-only":
                continue
            question = _require(row, "problem", spec.name)
            solution = _pop(row, "solution")
            subject = str(row.get("subject", ""))
            cot = _OLYMPIC_ARENA_DOMAIN.get(subject, "science")
            ex = _example(spec.name, question, solution, cot, "GAIR/OlympicArena/" + subject, row)
            by_split.setdefault(split, []).append(ex)
    for examples in by_split.values():
        yield from examples


def _load_omnimath(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_generic(name="KbsdJames/Omni-MATH", question_field="problem", split="test")``."""
    for row in rows(spec.subsets[0]):
        question = _require(row, "problem", spec.name)
        solution = _pop(row, "solution")
        yield _example(spec.name, question, solution, "math", "KbsdJames/Omni-MATH", row)


_AGIEVAL_PASSAGE_DOMAIN = {
    "sat_en": "english",
    "sat_math": "math",
    "lsat_ar": "english",
    "lsat_lr": "english",
    "lsat_rc": "english",
    "logiqa": "math",
}


def _load_agieval(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_agieval``: test + few_shot splits of 8 configs; ``math_agieval`` only at level 5."""
    for sub in spec.subsets:
        conf = sub.key
        for row in rows(sub):
            if conf in _AGIEVAL_PASSAGE_DOMAIN:
                passage = _pop(row, "passage", default="") or ""
                q = _require(row, "question", spec.name)
                options = _pop(row, "options", default=[]) or []
                # Official quirk kept verbatim: (passage + "\n\n").strip() drops the separator again,
                # so passage and question are concatenated directly.
                question = (passage + "\n\n").strip() + q + "\n" + "\n".join(options)
                cot = _AGIEVAL_PASSAGE_DOMAIN[conf]
            elif conf == "math_agieval":
                if row.get("level") != 5:  # "Only take most difficult questions"
                    continue
                question = _require(row, "question", spec.name)
                cot = "math"
            else:  # aqua_rat: question only (the official code does not append the options)
                question = _require(row, "question", spec.name)
                cot = "math"
            solution = _pop(row, "solution")
            yield _example(spec.name, question, solution, cot, "baber/agieval/" + conf, row)


#: Instruction prepended to every crossword clue (collect_data.py ``load_xword``).
XWORD_INSTRUCTION = "Solve the crossword puzzle. You are presented with a clue as input and the number of letters in brackets."


def _load_xword(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_xword``: ``0xharib/xword1``; the clue follows ``### Clue: `` in ``input``."""
    for row in rows(spec.subsets[0]):
        raw = str(_require(row, "input", spec.name))
        if "### Clue: " not in raw:
            raise ValueError(f"{spec.name}: input without '### Clue: ' marker: {raw[:80]!r}")
        question = XWORD_INSTRUCTION + "\n\n" + raw.split("### Clue: ")[1]
        solution = _pop(row, "output")
        yield _example(spec.name, question, solution, "crossword", "0xharib/xword1", row)


def _load_olympiad_bench(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_olympiad_bench``: English text-only open-ended (OE) and theorem-proving (TP) configs."""
    for sub in spec.subsets:
        for row in rows(sub):
            question = _require(row, "question", spec.name)
            sol = _pop(row, "solution")
            solution = sol[0] if isinstance(sol, list) and sol else sol  # official: solution[0]
            source_type = f"Hothan/OlympiadBench/{row.get('question_type', '')}/{row.get('subject', '')}"
            yield _example(spec.name, question, solution, "math", source_type, row)


def aime_year(row: Mapping[str, Any]) -> int:
    """Year of a ``qq8933/AIME_1983_2024`` row; its ``ID`` looks like ``"1983-1"`` (add_aime.py)."""
    if "Year" in row and row["Year"] is not None:
        return int(row["Year"])
    return int(str(row["ID"]).split("-")[0])


def _load_aime(spec: SourceSpec, rows: RowsFn, *, max_year: int = AIME_MAX_TRAIN_YEAR) -> Iterator[S1Example]:
    """``add_aime.py``: historical AIME problems up to ``max_year`` (1983–2021, Table B.13)."""
    for row in rows(spec.subsets[0]):
        if aime_year(row) > max_year:
            continue
        question = _require(row, "Question", spec.name)
        solution = _pop(row, "Answer")
        yield _example(spec.name, question, solution, "math", "qq8933/AIME_1983_2024", row)


def _load_theoremqa(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_theoremqa``: test split, questions without a picture."""
    for row in rows(spec.subsets[0]):
        if row.get("Picture") is not None:
            continue
        question = _require(row, "Question", spec.name)
        solution = _pop(row, "Answer")
        source_type = "TIGER-Lab/TheoremQA/" + str(row.get("Answer_type", ""))
        yield _example(spec.name, question, solution, "math", source_type, row)


def _load_usaco(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_usaco``: coding questions without reference solution."""
    for row in rows(spec.subsets[0]):
        question = str(_require(row, "question", spec.name)).strip()
        yield _example(spec.name, question, None, "coding", "codegenning/usacobench_formatted", row)


_JEEBENCH_DOMAIN = {"math": "math", "phy": "math", "chem": "science"}


def _load_jeebench(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_jeebench``: the gold answer is the solution; physics counts as math."""
    for row in rows(spec.subsets[0]):
        question = _require(row, "question", spec.name)
        solution = _pop(row, "gold")
        subject = str(row.get("subject", ""))
        cot = _JEEBENCH_DOMAIN.get(subject, "science")
        yield _example(spec.name, question, solution, cot, "daman1209arora/jeebench/" + subject, row)


#: Multiple-choice layout added to the GPQA training questions by ``data/fix_gpqa.py``.
GPQA_TRAIN_TEMPLATE = (
    "{Question}\nAnswer Choices:\n(A) {choice1}\n(B) {choice2}\n(C) {choice3}\n(D) {choice4}"
)


def gpqa_train_format(
    question: str, correct: str, incorrect: Sequence[str], explanation: str | None, *, seed: int = 42
) -> tuple[str, str, str]:
    """``fix_gpqa.py``: shuffle the 4 options and append ``Answer: <letter>`` to the solution.

    The official script draws the shuffles from one global ``random.seed(42)`` stream in s1K order,
    which cannot be reproduced outside that dataset; here each question gets its own stream seeded
    with ``(seed, question)`` so the letter is reproducible. Returns (question, solution, letter).
    """
    choices = [c.strip("\n") for c in (*incorrect, correct)]
    random.Random(f"{seed}|{question}").shuffle(choices)
    letter = chr(65 + choices.index(correct.strip("\n")))
    q = GPQA_TRAIN_TEMPLATE.format(
        Question=question, choice1=choices[0], choice2=choices[1], choice3=choices[2], choice4=choices[3]
    )
    solution = (explanation or "") + "\n\n" + "Answer: " + letter
    return q, solution, letter


def _load_gpqa(
    spec: SourceSpec, rows: RowsFn, *, format_choices: bool = True, shuffle_seed: int = 42
) -> Iterator[S1Example]:
    """``load_gpqa_extended``: ``gpqa_extended`` minus the ``gpqa_diamond`` questions (DECISIONS D-S1-11),
    then the ``fix_gpqa.py`` multiple-choice formatting (``format_choices``)."""
    extended, diamond = spec.subsets
    diamond_questions = {r.get("Question") for r in rows(diamond)}
    for row in rows(extended):
        if row.get("Question") in diamond_questions:
            continue
        raw_question = _require(row, "Question", spec.name)
        explanation = _pop(row, "Explanation")
        extra: dict[str, Any] = {}
        question, solution = raw_question, explanation
        if format_choices:
            incorrect = [str(row.get(f"Incorrect Answer {i}", "")) for i in (1, 2, 3)]
            question, solution, letter = gpqa_train_format(
                raw_question, str(row.get("Correct Answer", "")), incorrect, explanation, seed=shuffle_seed
            )
            extra = {"raw_question": raw_question, "answer_letter": letter}
        yield _example(spec.name, question, solution, "science", "Idavidrein/gpqa", row, **extra)


_SCIEVAL_DOMAIN = {
    "SocraticQA": "science",
    "reagent selection": "science",
    "MedQA": "health science",
    "PubMedQA": "health science",
}


def _clean_scieval_question(q: str) -> str:
    """Drop the trailing ``\\n\\nAnswer:`` and turn ``Optimal X:`` prompts into questions (official)."""
    return (
        q.split("\n\nAnswer:")[0]
        .replace("\nOptimal solvent:", "\nWhat is the optimal solvent?")
        .replace("\nOptimal ligand:", "\nWhat is the optimal ligand?")
        .replace("\nOptimal reactant:", "\nWhat is the optimal reactant?")
    )


def _load_scieval(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_scieval``: test + validation, only rows with an answer."""
    for row in rows(spec.subsets[0]):
        if row.get("answer") is None:
            continue
        question = _clean_scieval_question(str(_require(row, "question", spec.name)))
        answer = row.pop("answer")
        solution = answer[0] if isinstance(answer, list) and answer else answer  # official: answer[0]
        task = str(row.get("task_name", ""))
        cot = _SCIEVAL_DOMAIN.get(task, "science")
        source_type = f"OpenDFM/SciEval/{row.get('category', '')}/{row.get('type', '')}/{task}"
        yield _example(spec.name, question, solution, cot, source_type, row)


def select_scieval(
    examples: list[S1Example], n: int = 250, seed: int = OFFICIAL_SELECTION_SEED
) -> list[S1Example]:
    """Port of ``select_examples_scieval`` (task- and topic-balanced subsample, ``DS_TO_SELECTION``).

    Kept as in the official code, including its quirks: one row can be appended twice (once for its
    topic, once for its task; the final deduplication removes the copy) and the loop only stops when
    the list length hits ``n`` exactly. The force-kept ``TMP_QUESTIONS_TO_KEEP`` are not reproduced.
    """
    if not examples:
        return []
    metas = [ex.metadata for ex in examples]
    tasks = {m.get("task_name") for m in metas}
    per_task = {t: math.ceil(n / len(tasks)) for t in tasks}
    topics = {m.get("topic") for m in metas}
    socratic = per_task.get("SocraticQA", 0)
    per_topic = {t: math.ceil(socratic / len(topics)) for t in topics}
    selected: list[S1Example] = []
    for i in _shuffled_indices(len(examples), seed):
        ex, meta = examples[i], metas[i]
        topic, task = meta.get("topic"), meta.get("task_name")
        if topic in topics and per_topic[topic] > 0:
            selected.append(ex)
            per_topic[topic] -= 1
            if "SocraticQA" in per_task:
                per_task["SocraticQA"] -= 1
        if task in tasks and per_task[task] > 0:
            selected.append(ex)
            per_task[task] -= 1
        if len(selected) == n:
            break
    return selected


def _load_livecodebench(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_livecodebench``: hard problems of ``release_v1``–``release_v3``.

    The releases are cumulative, so the same problem appears under several versions; the global
    deduplication of :func:`collect` keeps the first one (as the official final ``is_unique`` filter).
    """
    for sub in spec.subsets:
        version = sub.version_tag or sub.key
        for row in rows(sub):
            if row.get("difficulty") != "hard":
                continue
            question = str(_require(row, "question_content", spec.name)).strip()
            yield _example(spec.name, question, None, "coding", f"LiveCodeBench/{version}", row)


_QUESTION_KEYS = ("question", "Question", "problem", "Problem")
_SOLUTION_KEYS = ("solution", "Solution", "answer", "Answer")
_DIFFICULTY_KEYS = ("difficulty", "Difficulty", "level", "Level")


def _load_user_dataset(
    spec: SourceSpec, rows: RowsFn, *, source_type: str, hard_only: bool = False
) -> Iterator[S1Example]:
    """s1-prob / s1-teasers: the released Hub dataset or a local file with question/solution fields."""
    for row in rows(spec.subsets[0]):
        qkey = next((k for k in _QUESTION_KEYS if k in row), None)
        if qkey is None:
            raise KeyError(
                f"{spec.name}: no question field (one of {_QUESTION_KEYS}); columns are {sorted(row)}"
            )
        if hard_only:
            dkey = next((k for k in _DIFFICULTY_KEYS if k in row), None)
            # "We only take examples with the highest difficulty level ("Hard")" (App. B.4.1)
            if dkey is not None and str(row[dkey]).strip().lower() != "hard":
                continue
        question = str(row.pop(qkey)).strip()
        solution = _pop(row, *_SOLUTION_KEYS)
        yield _example(spec.name, question, solution, "math", source_type, row)


def _load_s1_prob(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_statsqual``: Stanford Statistics PhD qualifying exams, probability section (App. B.4.1)."""
    yield from _load_user_dataset(spec, rows, source_type="simplescaling/s1-prob")


def _load_s1_teasers(spec: SourceSpec, rows: RowsFn) -> Iterator[S1Example]:
    """``load_quant``: PuzzledQuant brain-teasers, difficulty "Hard" only (App. B.4.1)."""
    yield from _load_user_dataset(spec, rows, source_type="simplescaling/s1-teasers", hard_only=True)


# ------------------------------------------------------------------------------------------ registry
def _subsets(path: str, configs: Iterable[str], splits: tuple[str, ...]) -> tuple[HFSubset, ...]:
    return tuple(HFSubset(path, c, splits) for c in configs)


_SPECS: tuple[SourceSpec, ...] = (
    # Counts and descriptions: Table B.13 (App. B.4.4); Hub ids and filters: collect_data.py.
    SourceSpec(
        "NuminaMATH",
        30_660,
        "Math problems from online websites",
        (
            HFSubset("AI-MO/NuminaMath-CoT", None, ("train",), label="main"),
            HFSubset("simplescaling/numinamath_500", None, ("train",), label="keep"),
        ),
        _load_numinamath,
        "collect_data.py:load_numinamath",
    ),
    SourceSpec(
        "MATH",
        11_999,
        "Math problems from competitions",
        (HFSubset("simplescaling/openaimath", None, ("train",)),),
        _load_math,
        "collect_data.py:load_math",
    ),
    SourceSpec(
        "OlympicArena",
        4_250,
        "Astronomy, Biology, Chemistry, Computer Science, Geography, Math, and Physics olympiad questions",
        _subsets(
            "GAIR/OlympicArena",
            ("Math", "Physics", "Chemistry", "Biology", "Geography", "Astronomy", "CS"),
            ("test", "val"),
        ),
        _load_olympic_arena,
        "collect_data.py:load_olympic_arena",
    ),
    SourceSpec(
        "OmniMath",
        4_238,
        "Math problems from competitions",
        (HFSubset("KbsdJames/Omni-MATH", None, ("test",)),),
        _load_omnimath,
        "collect_data.py:load_generic(KbsdJames/Omni-MATH)",
    ),
    SourceSpec(
        "AGIEval",
        2_385,
        "English, Law, Logic and Math problems from the SAT, LSAT and other exams",
        _subsets(
            "baber/agieval",
            ("sat_en", "sat_math", "lsat_ar", "lsat_lr", "lsat_rc", "logiqa", "aqua_rat", "math_agieval"),
            ("test", "few_shot"),
        ),
        _load_agieval,
        "collect_data.py:load_agieval",
    ),
    SourceSpec(
        "xword",
        999,
        "Crossword puzzles",
        (HFSubset("0xharib/xword1", None, ("train",)),),
        _load_xword,
        "collect_data.py:load_xword",
        select_n=1000,  # DS_TO_SELECTION: "High-quality but a lot so take 1000"
    ),
    SourceSpec(
        "OlympiadBench",
        896,
        "Math and Physics olympiad questions",
        _subsets(
            "Hothan/OlympiadBench",
            ("OE_TO_maths_en_COMP", "OE_TO_physics_en_COMP", "TP_TO_maths_en_COMP", "TP_TO_physics_en_COMP"),
            ("train",),
        ),
        _load_olympiad_bench,
        "collect_data.py:load_olympiad_bench",
    ),
    SourceSpec(
        "AIME",
        890,
        "American Invitational Mathematics Examination",
        (HFSubset("qq8933/AIME_1983_2024", None, ("train",)),),
        _load_aime,
        "add_aime.py:process_example",
    ),
    SourceSpec(
        "TheoremQA",
        747,
        "Computer Science, Finance, Math, and Physics university-level questions relating to theorems",
        (HFSubset("TIGER-Lab/TheoremQA", None, ("test",)),),
        _load_theoremqa,
        "collect_data.py:load_theoremqa",
    ),
    SourceSpec(
        "USACO",
        519,
        "Code problems from the USA Computing Olympiad",
        (HFSubset("codegenning/usacobench_formatted", None, ("test",)),),
        _load_usaco,
        "collect_data.py:load_usaco",
    ),
    SourceSpec(
        "JEEBench",
        515,
        "Chemistry, Math, and Physics problems used in the university entrance examination of the Indian "
        "Institute of Technology",
        (HFSubset("daman1209arora/jeebench", None, ("test",)),),
        _load_jeebench,
        "collect_data.py:load_jeebench",
    ),
    SourceSpec(
        "GPQA",
        348,
        "PhD-Level Science Questions",
        (
            HFSubset("Idavidrein/gpqa", "gpqa_extended", ("train",)),
            HFSubset("Idavidrein/gpqa", "gpqa_diamond", ("train",)),
        ),
        _load_gpqa,
        "collect_data.py:load_gpqa_extended + fix_gpqa.py",
        gated=True,
    ),
    SourceSpec(
        "SciEval",
        227,
        "Biology, Chemistry, and Physics problems from various sources",
        (HFSubset("OpenDFM/SciEval", None, ("test", "validation")),),
        _load_scieval,
        "collect_data.py:load_scieval + select_examples_scieval",
        select_n=250,  # DS_TO_SELECTION
    ),
    SourceSpec(
        "LiveCodeBench",
        151,
        "Code problems from coding websites (LeetCode, AtCoder, and CodeForces)",
        tuple(
            HFSubset("livecodebench/code_generation_lite", None, ("test",), version_tag=v)
            for v in ("release_v1", "release_v2", "release_v3")
        ),
        _load_livecodebench,
        "collect_data.py:load_livecodebench",
    ),
    SourceSpec(
        "s1-prob",
        182,
        "Stanford statistics qualifying exams",
        (HFSubset("simplescaling/s1-prob", None, ("train",)),),
        _load_s1_prob,
        "collect_data.py:load_statsqual",
        public_raw=False,
    ),
    SourceSpec(
        "s1-teasers",
        23,
        "Math brain-teasers crawled from the Internet",
        (HFSubset("simplescaling/s1-teasers", None, ("train",)),),
        _load_s1_teasers,
        "collect_data.py:load_quant",
        public_raw=False,
    ),
)

#: Table B.13 sources by name, in table order.
SOURCES: dict[str, SourceSpec] = {s.name: s for s in _SPECS}

#: Order of ``DS_TO_SELECTION`` in collect_data.py, then AIME (added by add_aime.py). The global
#: deduplication keeps the first occurrence, so the order decides which source a duplicate goes to.
OFFICIAL_ORDER: tuple[str, ...] = (
    "MATH",
    "OlympicArena",
    "TheoremQA",
    "NuminaMATH",
    "OmniMath",
    "SciEval",
    "OlympiadBench",
    "JEEBench",
    "AGIEval",
    "s1-prob",
    "GPQA",
    "xword",
    "USACO",
    "s1-teasers",
    "LiveCodeBench",
    "AIME",
)

_ALIASES = {
    "numinamath": "NuminaMATH",
    "omni-math": "OmniMath",
    "omnimath": "OmniMath",
    "xword": "xword",
    "crossword": "xword",
    "aime 1983-2021": "AIME",
    "aime 1983–2021": "AIME",
    "statsqual": "s1-prob",
    "quant": "s1-teasers",
    "gpqa (excluding diamond)": "GPQA",
}


def resolve_source(name: str) -> str:
    """Canonical Table B.13 name (case-insensitive; a few official aliases accepted)."""
    if name in SOURCES:
        return name
    low = name.strip().lower()
    for canon in SOURCES:
        if canon.lower() == low:
            return canon
    if low in _ALIASES:
        return _ALIASES[low]
    raise KeyError(f"unknown s1 source {name!r}; known: {', '.join(SOURCES)}")


# ------------------------------------------------------------------------------------- row providers
def read_local_rows(path: str | Path) -> list[Row]:
    """Rows of a local JSONL file, or of a JSON file holding a list (or ``{"rows"|"data"|split: [...]}``)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return [dict(r) for r in data]
    if isinstance(data, dict):
        for key in ("rows", "data", "examples"):
            if isinstance(data.get(key), list):
                return [dict(r) for r in data[key]]
        if all(isinstance(v, list) for v in data.values()):  # {"train": [...], "test": [...]}
            return [{**r, "_split": split} for split, rs in data.items() for r in rs]
    raise ValueError(f"{p}: expected a JSONL file or a JSON list of records")


class _LocalRows:
    def __init__(self, path: str | Path, spec: SourceSpec) -> None:
        self.path = Path(path)
        self.primary = spec.subsets[0].key
        self._rows: list[Row] | None = None

    def __call__(self, subset: HFSubset) -> Iterator[Row]:
        """Rows of ``subset``; a row without ``_split`` belongs to the subset's first split."""
        if self._rows is None:
            self._rows = read_local_rows(self.path)
        for row in self._rows:
            if str(row.get("_subset", self.primary)) != subset.key:
                continue
            split = str(row.get("_split", subset.splits[0]))
            if split not in subset.splits:
                continue
            yield {**row, "_subset": subset.key, "_split": split}


class _HubRows:
    def __init__(self, spec: SourceSpec, cache_dir: str | Path | None) -> None:
        self.spec = spec
        self.cache_dir = cache_dir

    def __call__(self, subset: HFSubset) -> Iterator[Row]:
        import datasets  # lazy: heavy import, and never touched by tests that use local files

        kwargs: dict[str, Any] = {}
        if self.cache_dir is not None:
            kwargs["cache_dir"] = str(self.cache_dir)
        if subset.version_tag is not None:
            kwargs["version_tag"] = subset.version_tag
        for split in subset.splits:
            try:
                ds = datasets.load_dataset(subset.path, subset.config, split=split, **kwargs)
            except Exception as exc:
                where = "/".join(x for x in (subset.path, subset.config, subset.version_tag, split) if x)
                raise RuntimeError(
                    f"{self.spec.name}: could not load {where} from the Hugging Face Hub ({exc}). The Hub may be "
                    f"unreachable (DECISIONS D-ENV-2) or the dataset gated/script-based; pass "
                    f"local_files={{{self.spec.name!r}: <jsonl with the raw rows>}} instead."
                ) from exc
            for row in ds:
                # ``_``-prefixed keys never reach the metadata (see ``_example``)
                yield {**dict(row), "_subset": subset.key, "_split": split}


def load_source(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    local_file: str | Path | None = None,
    apply_selection: bool = True,
    **options: Any,
) -> list[S1Example]:
    """All examples of one source (before cross-source deduplication).

    ``options`` go to the source loader, e.g. ``max_year`` (AIME), ``format_choices`` (GPQA) or
    ``use_keep_list`` (NuminaMATH). ``apply_selection`` applies the official subsampling of xword
    (1,000) and SciEval (250).
    """
    spec = SOURCES[resolve_source(name)]
    rows: RowsFn = _LocalRows(local_file, spec) if local_file is not None else _HubRows(spec, cache_dir)
    examples = list(spec.convert(spec, rows, **options))
    if apply_selection and spec.select_n is not None:
        if spec.name == "SciEval":
            examples = select_scieval(examples, spec.select_n)
        else:
            examples = _first_n_shuffled(examples, spec.select_n)
    return examples


def collect(
    names: Iterable[str] | None = None,
    *,
    cache_dir: str | Path | None = None,
    local_files: Mapping[str, str | Path] | None = None,
    max_per_source: int | None = None,
    dedup: bool = True,
    apply_selection: bool = True,
    source_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> Iterator[S1Example]:
    """Yield the examples of ``names`` (default: the 16 sources, in the official order).

    ``dedup`` drops exact duplicate questions across sources, keeping the first one (the official
    final ``is_unique`` filter). Decontamination against the evaluation sets is a separate step
    (DECISIONS D-S1-13). ``max_per_source`` caps what each source yields (for smoke runs).
    """
    selected = list(OFFICIAL_ORDER) if names is None else [resolve_source(n) for n in names]
    local = {resolve_source(k): v for k, v in (local_files or {}).items()}
    opts = {resolve_source(k): dict(v) for k, v in (source_options or {}).items()}
    seen: set[str] = set()
    for name in selected:
        examples = load_source(
            name,
            cache_dir=cache_dir,
            local_file=local.get(name),
            apply_selection=apply_selection,
            **opts.get(name, {}),
        )
        n = 0
        for ex in examples:
            if max_per_source is not None and n >= max_per_source:
                break
            if dedup:
                if ex.question in seen:
                    continue
                seen.add(ex.question)
            n += 1
            yield ex
        log.info("s1 source %s: %d examples (Table B.13: %d)", name, n, SOURCES[name].expected_count)


def count_by_source(examples: Iterable[S1Example]) -> dict[str, int]:
    return dict(Counter(ex.source for ex in examples))


def check_counts(counts: Mapping[str, int], *, rel_tol: float = 0.0, require_all: bool = False) -> list[str]:
    """Deviations of measured per-source counts from Table B.13 (an empty list means none).

    ``rel_tol`` tolerates relative deviations up to that fraction; ``require_all`` also reports
    sources absent from ``counts``. The total is checked against 59,029 when every source is present.
    """
    issues: list[str] = []
    resolved: dict[str, int] = {}
    for name, n in counts.items():
        try:
            resolved[resolve_source(name)] = resolved.get(resolve_source(name), 0) + int(n)
        except KeyError:
            issues.append(f"{name}: not a Table B.13 source (measured {n:,})")
    for name, spec in SOURCES.items():
        if name not in resolved:
            if require_all:
                issues.append(f"{name}: missing (Table B.13: {spec.expected_count:,})")
            continue
        got, ref = resolved[name], spec.expected_count
        if got != ref and abs(got - ref) > rel_tol * ref:
            issues.append(f"{name}: measured {got:,} vs Table B.13 {ref:,} ({(got - ref) / ref:+.1%})")
    if all(name in resolved for name in SOURCES):
        total = sum(resolved[n] for n in SOURCES)
        if total != TABLE_B13_TOTAL and abs(total - TABLE_B13_TOTAL) > rel_tol * TABLE_B13_TOTAL:
            issues.append(
                f"total: measured {total:,} vs Table B.13 {TABLE_B13_TOTAL:,} "
                f"({(total - TABLE_B13_TOTAL) / TABLE_B13_TOTAL:+.1%})"
            )
    return issues


# -------------------------------------------------------------------------------- released datasets
#: Datasets published by the authors (README of github.com/simplescaling/s1, "Artifacts").
RELEASED: dict[str, str] = {
    "s1K": "simplescaling/s1K",
    "s1K-1.1": "simplescaling/s1K-1.1",
    "59K": "simplescaling/data_ablation_full59K",
}

QWEN_7B = "Qwen/Qwen2.5-7B-Instruct"
QWEN_32B = "Qwen/Qwen2.5-32B-Instruct"

# Teacher-specific columns. Confirmed in the official code: ``thinking_trajectories`` (list of str) and
# ``attempt`` (data/tokenization.py, data/gemini.py), ``gemini_attempt``/``deepseek_attempt`` and
# ``gemini_grade``/``deepseek_grade`` (+ ``_reason``) of s1K-1.1 (data/grading.ipynb), the features
# ``isqwen7bcorrect``, ``isqwen32bcorrect``, ``isgeminicorrect``, ``gemini_length`` and ``domain``
# (data/featurization.py, data/filter.ipynb). ``*_thinking_trajectory`` of s1K-1.1 is NOT confirmed.
_TEACHER_COLUMNS: dict[str, dict[str, tuple[str, ...]]] = {
    "gemini": {
        "thinking": ("thinking_trajectories", "gemini_thinking_trajectory", "gemini_thinking_trajectories"),
        "attempt": ("attempt", "gemini_attempt"),
        "grade": ("gemini_grade",),
    },
    "deepseek": {
        "thinking": ("deepseek_thinking_trajectory", "deepseek_thinking_trajectories"),
        "attempt": ("deepseek_attempt",),
        "grade": ("deepseek_grade",),
    },
}

_SOURCE_TYPE_DATASETS: tuple[tuple[str, str], ...] = (
    ("NuminaMath-CoT", "NuminaMATH"),
    ("openaimath", "MATH"),
    ("OlympicArena", "OlympicArena"),
    ("Omni-MATH", "OmniMath"),
    ("agieval", "AGIEval"),
    ("xword1", "xword"),
    ("OlympiadBench", "OlympiadBench"),
    ("AIME_1983_2024", "AIME"),
    ("TheoremQA", "TheoremQA"),
    ("usacobench_formatted", "USACO"),
    ("jeebench", "JEEBench"),
    ("gpqa", "GPQA"),
    ("SciEval", "SciEval"),
    ("s1-prob", "s1-prob"),
    ("stats_qual", "s1-prob"),
    ("s1-teasers", "s1-teasers"),
    ("quant", "s1-teasers"),
)


def source_from_source_type(source_type: str | None) -> str | None:
    """Table B.13 name of an official ``source_type`` string (organisation-agnostic: the released
    data uses ``qfq/…`` where the script writes ``simplescaling/…``), or ``None`` if unknown."""
    if not source_type:
        return None
    parts = str(source_type).split("/")
    if parts[0] == "LiveCodeBench":
        return "LiveCodeBench"
    if len(parts) < 2:
        return None
    for dataset, name in _SOURCE_TYPE_DATASETS:
        if parts[1] == dataset:
            return name
    return None


def _msc_title_to_code() -> dict[str, str]:
    path = Path(__file__).with_name("msc.json")
    if not path.exists():  # pragma: no cover - shipped with the package
        return {}
    return {str(n["title"]): str(n["code"]) for n in json.loads(path.read_text(encoding="utf-8"))}


def _parse_metadata(value: Any) -> dict[str, Any]:
    """The official ``metadata`` column is ``str(dict)`` (collect_data.py); parse it back if possible."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return {"raw_metadata": value}
        if isinstance(parsed, Mapping):
            return {str(k): _jsonable(v) for k, v in parsed.items()}
        return {"raw_metadata": value}
    return {}


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("yes", "true", "1"):
            return True
        if low in ("no", "false", "0"):
            return False
        return None
    return bool(value)


def _first_column(row: Mapping[str, Any], names: Sequence[str]) -> str | None:
    return next((c for c in names if c in row and row[c] is not None), None)


def released_row_to_example(
    row: Mapping[str, Any],
    *,
    dataset: str,
    teacher: str | None = None,
    require_trace: bool = True,
    msc_codes: Mapping[str, str] | None = None,
) -> S1Example:
    """Map one row of a released s1 dataset to :class:`S1Example` (see :func:`load_released`)."""
    columns = sorted(row)
    if "question" not in row:
        raise KeyError(f"{dataset}: no 'question' column; columns found: {columns}")
    if teacher is None:
        teacher = "deepseek" if _first_column(row, _TEACHER_COLUMNS["deepseek"]["thinking"]) else "gemini"
    if teacher not in _TEACHER_COLUMNS:
        raise ValueError(f"unknown teacher {teacher!r}; expected one of {sorted(_TEACHER_COLUMNS)}")
    cols = _TEACHER_COLUMNS[teacher]
    tcol = _first_column(row, cols["thinking"])
    if tcol is None and require_trace:
        raise KeyError(
            f"{dataset}: no {teacher} reasoning-trace column (looked for {list(cols['thinking'])}); "
            f"columns found: {columns}"
        )
    thinking: str | None = None
    if tcol is not None:
        value = row[tcol]
        thinking = "\n".join(str(v) for v in value) if isinstance(value, list | tuple) else str(value)
    acol = _first_column(row, cols["attempt"])
    attempt = None if acol is None else str(row[acol])

    source_type = row.get("source_type")
    meta = _parse_metadata(row.get("metadata"))
    meta["source_type"] = source_type
    meta["released_dataset"] = dataset
    meta["teacher"] = teacher
    used = {"question", "solution", "cot_type", "source_type", "metadata", tcol, acol}

    teacher_correct: bool | None = None
    gcol = _first_column(row, cols["grade"])
    if gcol is not None:
        teacher_correct = _as_bool(row[gcol])
        meta["teacher_grade_column"] = gcol
        used.add(gcol)
    elif teacher == "gemini" and "isgeminicorrect" in row:
        teacher_correct = _as_bool(row["isgeminicorrect"])
        used.add("isgeminicorrect")

    model_correct: dict[str, bool | None] = {}
    for col, model in (("isqwen7bcorrect", QWEN_7B), ("isqwen32bcorrect", QWEN_32B)):
        if col in row:
            model_correct[model] = _as_bool(row[col])
            used.add(col)

    thinking_length = None
    if teacher == "gemini" and row.get("gemini_length") is not None:
        thinking_length = int(row["gemini_length"])
        used.add("gemini_length")

    domain = None
    if row.get("domain") is not None:
        raw = str(row["domain"])
        codes = msc_codes if msc_codes is not None else _msc_title_to_code()
        domain = raw if re.fullmatch(r"\d{2}", raw) else codes.get(raw)
        if domain is None:
            meta["domain_title"] = raw
        used.add("domain")

    extra = {k: _jsonable(v) for k, v in row.items() if k not in used and k != "cot"}
    if extra:
        meta["extra_columns"] = extra
    solution = row.get("solution")
    source = source_from_source_type(source_type)
    if source is None:
        meta["unmapped_source_type"] = True
    return S1Example(
        question=str(row["question"]),
        solution=None if solution is None else str(solution),
        source=source or str(source_type or "unknown"),
        cot_type=str(row.get("cot_type") or "math"),
        metadata=meta,
        thinking=thinking,
        attempt=attempt,
        teacher_correct=teacher_correct,
        model_correct=model_correct,
        domain=domain,
        thinking_length=thinking_length,
    )


def load_released(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    split: str = "train",
    path: str | Path | None = None,
    teacher: str | None = None,
    require_trace: bool = True,
) -> list[S1Example]:
    """Load ``s1K``, ``s1K-1.1`` or ``59K`` (``simplescaling/data_ablation_full59K``) as examples.

    ``path`` reads a local JSON/JSONL export instead of the Hub. ``teacher`` picks the trace columns
    (``"gemini"`` or ``"deepseek"``); by default s1K-1.1 uses the r1 (deepseek) traces, which is what
    s1K-1.1 adds (README), and the other datasets the Gemini ``thinking_trajectories``. A missing
    column raises a :class:`KeyError` that lists the columns found.
    """
    key = next((k for k, v in RELEASED.items() if name in (k, v)), None)
    if key is None:
        raise KeyError(f"unknown released dataset {name!r}; expected one of {sorted(RELEASED)}")
    hf_id = RELEASED[key]
    if teacher is None and key == "s1K-1.1":
        teacher = "deepseek"
    if path is not None:
        rows: Iterable[Mapping[str, Any]] = read_local_rows(path)
    else:
        import datasets

        kwargs: dict[str, Any] = {} if cache_dir is None else {"cache_dir": str(cache_dir)}
        try:
            rows = datasets.load_dataset(hf_id, split=split, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"could not load {hf_id} from the Hugging Face Hub ({exc}); pass path=<local export> "
                "(DECISIONS D-ENV-2)"
            ) from exc
    codes = _msc_title_to_code()
    return [
        released_row_to_example(
            dict(r), dataset=hf_id, teacher=teacher, require_trace=require_trace, msc_codes=codes
        )
        for r in rows
    ]


__all__ = [
    "AIME_MAX_TRAIN_YEAR",
    "GPQA_TRAIN_TEMPLATE",
    "OFFICIAL_ORDER",
    "QWEN_7B",
    "QWEN_32B",
    "RELEASED",
    "SOURCES",
    "TABLE_B13_TOTAL",
    "XWORD_INSTRUCTION",
    "HFSubset",
    "SourceSpec",
    "aime_year",
    "check_counts",
    "collect",
    "count_by_source",
    "gpqa_train_format",
    "load_released",
    "load_source",
    "read_local_rows",
    "released_row_to_example",
    "resolve_source",
    "select_scieval",
    "source_from_source_type",
]
