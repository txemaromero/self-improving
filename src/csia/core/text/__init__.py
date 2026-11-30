"""Text utilities shared by every module (docs/ARCHITECTURE.md §3.9).

* normalization (strip punctuation, lowercase, remove digits) as used for SBP near-duplicate removal
  (§3.3.2, Ap. B.1.1);
* word n-grams and k-token shingles (13-token shingles, Ap. B.1.1);
* n-gram overlap statistics (lexical diversity, Table 2.3);
* 8-gram decontamination (s1, Ap. B.4.1/B.4.4);
* MinHash near-duplicate detection (Duplicate@1M, DECISIONS D-SBP-6).
"""

from csia.core.text.minhash import minhash_signature, near_duplicate_flags
from csia.core.text.ngrams import (
    NgramIndex,
    has_shared_shingle,
    has_shingle_repetition,
    ngram_overlap_fraction,
    ngrams,
    shingles,
)
from csia.core.text.normalize import normalize, word_tokenize

__all__ = [
    "NgramIndex",
    "has_shared_shingle",
    "has_shingle_repetition",
    "minhash_signature",
    "near_duplicate_flags",
    "ngram_overlap_fraction",
    "ngrams",
    "normalize",
    "shingles",
    "word_tokenize",
]
