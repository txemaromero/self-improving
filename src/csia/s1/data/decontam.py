"""Decontamination and deduplication (App. B.4.1, B.4.4).

The thesis excludes "any question with more than 8-gram overlap" with the evaluation benchmarks (MATH500,
GPQA Diamond, AIME24) and deduplicates. Following the official ``data/decontaminate_util.py`` the text is
lower-cased with whitespace collapsed and split into word n-grams; a question is contaminated if it shares
at least one 8-gram with any evaluation question (DECISIONS D-S1-13). Deduplication is exact on the same
normalisation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from csia.core.text import NgramIndex
from csia.s1.data.schema import S1Example

NGRAM = 8  # App. B.4.1


def normalize_for_ngrams(text: str) -> list[str]:
    """Official ``normalize_string``: lower-case, collapse whitespace; word tokens."""
    return " ".join(text.lower().split()).split()


@dataclass(frozen=True)
class DecontamStats:
    total: int
    contaminated: int
    duplicates: int
    kept: int


def build_index(eval_questions: Iterable[str], n: int = NGRAM) -> NgramIndex:
    idx = NgramIndex(n)
    for q in eval_questions:
        idx.add(normalize_for_ngrams(q))
    return idx


def decontaminate(
    examples: Sequence[S1Example], eval_questions: Iterable[str], *, n: int = NGRAM
) -> tuple[list[S1Example], DecontamStats]:
    idx = build_index(eval_questions, n)
    seen: set[str] = set()
    kept: list[S1Example] = []
    contaminated = duplicates = 0
    for ex in examples:
        tokens = normalize_for_ngrams(ex.question)
        if idx.is_contaminated(tokens):
            contaminated += 1
            continue
        key = " ".join(tokens)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        kept.append(ex)
    return kept, DecontamStats(len(examples), contaminated, duplicates, len(kept))


def overlapping(selected: Sequence[S1Example], eval_questions: Iterable[str], *, n: int = NGRAM) -> list[str]:
    """Re-check after selection (App. B.4.4: "None of the selected samples overlap")."""
    idx = build_index(eval_questions, n)
    return [ex.id for ex in selected if idx.is_contaminated(normalize_for_ngrams(ex.question))]
