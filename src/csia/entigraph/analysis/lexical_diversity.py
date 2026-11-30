"""Lexical overlap between synthetic text and its source article (§2.5.2, Table 2.3).

Thesis procedure (§2.5.2): randomly select 100 QuALITY articles, tokenize with the Llama 3.1 tokenizer,
count the n-grams of the synthetic data (occurrences) that appear in the set of n-grams of the raw
article, sum over articles and normalise by the total number of synthetic tokens generated for those
articles; n ∈ {2, 4, 8, 16}. Reported as a percentage.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from csia.core.data import read_sharded_jsonl
from csia.core.repro import derive_seed
from csia.core.text import ngrams

DEFAULT_NS = (2, 4, 8, 16)  # Table 2.3


def synthetic_by_doc(corpus_dir: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for rec in read_sharded_jsonl(corpus_dir):
        out[rec["doc"]].append(rec["text"])
    return dict(out)


def ngram_overlap_percent(
    synthetic: Mapping[str, Sequence[str]],
    sources: Mapping[str, str],
    tokenize: Any,
    *,
    ns: Iterable[int] = DEFAULT_NS,
    n_articles: int | None = 100,
    seed: int = 0,
) -> dict[int, float]:
    """``tokenize(text) -> list[int|str]``. Returns {n: percentage}."""
    uids = sorted(u for u in synthetic if u in sources)
    if n_articles is not None and len(uids) > n_articles:
        uids = random.Random(derive_seed(seed, "lexical-articles")).sample(uids, n_articles)
    ns = tuple(ns)
    hits = dict.fromkeys(ns, 0)
    total_tokens = 0
    for uid in uids:
        src = tokenize(sources[uid])
        src_sets = {n: set(ngrams(src, n)) for n in ns}
        for text in synthetic[uid]:
            toks = tokenize(text)
            total_tokens += len(toks)
            for n in ns:
                hits[n] += sum(1 for g in ngrams(toks, n) if g in src_sets[n])
    return {n: 100.0 * hits[n] / max(1, total_tokens) for n in ns}
