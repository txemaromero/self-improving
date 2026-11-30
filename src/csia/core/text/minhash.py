"""MinHash / LSH near-duplicate detection (Duplicate@1M, DECISIONS D-SBP-6)."""

from __future__ import annotations

from collections.abc import Sequence

from datasketch import MinHash, MinHashLSH

from csia.core.text.ngrams import shingles
from csia.core.text.normalize import normalize, word_tokenize


def minhash_signature(text: str, *, num_perm: int = 128, shingle_size: int = 5, seed: int = 1) -> MinHash:
    tokens = word_tokenize(normalize(text))
    grams = shingles(tokens, shingle_size) if len(tokens) >= shingle_size else {tuple(tokens)}
    m = MinHash(num_perm=num_perm, seed=seed)
    m.update_batch([" ".join(g).encode("utf-8") for g in grams])
    return m


def near_duplicate_flags(
    texts: Sequence[str],
    *,
    threshold: float = 0.6,
    num_perm: int = 128,
    shingle_size: int = 5,
    seed: int = 1,
) -> list[bool]:
    """``flags[i]`` is True if document i has at least one *other* document with estimated
    Jaccard similarity >= ``threshold`` (LSH candidates verified with the MinHash estimate)."""
    sigs = [minhash_signature(t, num_perm=num_perm, shingle_size=shingle_size, seed=seed) for t in texts]
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, s in enumerate(sigs):
        lsh.insert(str(i), s)
    flags = [False] * len(texts)
    for i, s in enumerate(sigs):
        for key in lsh.query(s):
            j = int(key)
            if j != i and s.jaccard(sigs[j]) >= threshold:
                flags[i] = True
                break
    return flags
