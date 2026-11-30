"""n-grams, shingles, overlap statistics and n-gram decontamination."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)


def ngrams(tokens: Sequence[T], n: int) -> list[tuple[T, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def shingles(tokens: Sequence[T], k: int) -> set[tuple[T, ...]]:
    """Set of contiguous k-token windows."""
    return set(ngrams(tokens, k))


def has_shared_shingle(d1: Sequence[T], d2: Sequence[T], k: int = 13) -> bool:
    """True if ANY k-shingle of ``d1`` appears in ``d2``.

    SBP near-duplicate rule (§3.3.2, Ap. B.1.1): a pair (d1, d2) is discarded when any 13-token shingle
    of d1 appears in d2.
    """
    if len(d1) < k or len(d2) < k:
        return False
    s2 = shingles(d2, k)
    return any(tuple(d1[i : i + k]) in s2 for i in range(len(d1) - k + 1))


def has_shingle_repetition(tokens: Sequence[T], k: int = 13) -> bool:
    """True if some k-shingle occurs more than once inside one document (SBP repetition filter, §3.3.2)."""
    seen: set[tuple[T, ...]] = set()
    for i in range(len(tokens) - k + 1):
        s = tuple(tokens[i : i + k])
        if s in seen:
            return True
        seen.add(s)
    return False


def ngram_overlap_fraction(candidate: Sequence[T], reference: Sequence[T], n: int) -> float:
    """Fraction of ``candidate`` n-gram occurrences that also occur in ``reference``.

    Used for lexical diversity (Table 2.3): the percentage of synthetic n-grams present in the source
    article. Counted over occurrences (with multiplicity) so the normalization is by the number of
    synthetic n-grams, which tracks the number of synthetic tokens.
    """
    cand = ngrams(candidate, n)
    if not cand:
        return 0.0
    ref = set(ngrams(reference, n))
    return sum(1 for g in cand if g in ref) / len(cand)


class NgramIndex:
    """Set of n-grams from a reference collection, for contamination checks (s1, Ap. B.4.1)."""

    def __init__(self, n: int = 8) -> None:
        self.n = n
        self._grams: set[tuple[str, ...]] = set()
        self._sources: Counter[str] = Counter()

    def add(self, tokens: Sequence[str], source: str = "") -> None:
        new = shingles(tokens, self.n)
        self._grams.update(new)
        self._sources[source] += 1

    def add_many(self, docs: Iterable[Sequence[str]], source: str = "") -> None:
        for d in docs:
            self.add(d, source)

    def overlaps(self, tokens: Sequence[str]) -> int:
        """Number of distinct n-grams of ``tokens`` present in the index."""
        return sum(1 for g in shingles(tokens, self.n) if g in self._grams)

    def is_contaminated(self, tokens: Sequence[str], min_overlaps: int = 1) -> bool:
        return self.overlaps(tokens) >= min_overlaps

    def __len__(self) -> int:
        return len(self._grams)
