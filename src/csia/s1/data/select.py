"""Selecting s1K (App. B.4.2, Algorithm 2) and the data ablations of Table B.11.

Algorithm 2 (two-stage sampling), as transcribed from the thesis (docs/verification/s1.md §b):

1. **Pre-selection**: add every question whose teacher (Gemini) solution is correct and that comes from
   AIME or GPQA, and every correct MATH question whose thinking trace is longer than 5,600 tokens.
2. **Diversity × difficulty**: until |S| = N, choose a domain uniformly at random, rank its questions by
   thinking length (rank 0 = longest), sample one with weight 2^(−rank), remove it from the domain and
   drop exhausted domains.

DECISIONS D-S1-3: read literally, line 18 rebuilds Q_d every iteration (undoing the removal of line 28),
selected items remain in the pools and S can exceed N. We implement the evident intent — persistent
per-domain pools without the already selected questions, removal of each pick, and exactly N results
(an error if the pre-selection alone exceeds N or the pool runs out).
DECISIONS D-S1-2: the pre-selection pool is configurable (the text takes the 384 from the
quality-filtered pool of 51,581; Algorithm 2's input is the difficulty-filtered 24,496).
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from csia.core.repro import derive_seed
from csia.s1.data.schema import S1Example

PRESELECT_SOURCES = ("AIME", "GPQA")  # Algorithm 2, line 5
MATH_SOURCE = "MATH"  # Algorithm 2, line 8 (the MATH training source; the comment says "MATH500")
MATH_MIN_THINKING = 5600  # Algorithm 2, line 8: ThinkingLength(q) > 5600

Ablation = Literal["s1k", "random", "diverse", "longest", "full"]


class SelectionError(ValueError):
    pass


def _length(q: S1Example) -> int:
    return q.thinking_length or 0


def preselect(
    candidates: Sequence[S1Example], *, math_min_thinking: int = MATH_MIN_THINKING
) -> list[S1Example]:
    """Stage 1 of Algorithm 2 (lines 4–12)."""
    out = []
    for q in candidates:
        if not q.teacher_correct:
            continue
        if q.source in PRESELECT_SOURCES or (q.source == MATH_SOURCE and _length(q) > math_min_thinking):
            out.append(q)
    return out


def _rank_sample(rng: random.Random, pool: list[S1Example]) -> S1Example:
    """Weighted sample with weights 2^(−rank), rank 0 = longest trace (Algorithm 2, lines 20–24)."""
    ranked = sorted(pool, key=lambda q: (-_length(q), q.id))
    weights = [2.0 ** (-r) for r in range(len(ranked))]
    return rng.choices(ranked, weights=weights, k=1)[0]


def algorithm2(
    pool: Sequence[S1Example],
    n: int = 1000,
    *,
    seed: int = 0,
    preselect_from: Sequence[S1Example] | None = None,
    math_min_thinking: int = MATH_MIN_THINKING,
    length_weighting: bool = True,
) -> list[S1Example]:
    """Select exactly ``n`` questions. ``pool`` = difficulty-filtered questions with a ``domain``.

    ``preselect_from`` (default: ``pool``) is where stage 1 looks (DECISIONS D-S1-2).
    ``length_weighting=False`` gives uniform sampling within a domain (the 1K-diverse ablation).
    """
    rng = random.Random(derive_seed(seed, "s1-algorithm2"))
    selected: dict[str, S1Example] = {}
    for q in preselect(
        preselect_from if preselect_from is not None else pool, math_min_thinking=math_min_thinking
    ):
        selected.setdefault(q.id, q)
    if len(selected) > n:
        raise SelectionError(f"pre-selection alone gives {len(selected)} > n={n} questions")
    domains: dict[str, list[S1Example]] = defaultdict(list)
    for q in pool:
        if q.id not in selected:
            if q.domain is None:
                raise SelectionError(f"question {q.id} has no domain; run the domain classification first")
            domains[q.domain].append(q)
    while len(selected) < n:
        if not domains:
            raise SelectionError(f"pool exhausted with {len(selected)} < n={n} questions")
        d = rng.choice(sorted(domains))  # line 16: uniform over remaining domains
        qs = domains[d]
        q = _rank_sample(rng, qs) if length_weighting else rng.choice(sorted(qs, key=lambda x: x.id))
        selected[q.id] = q  # line 26
        qs.remove(q)  # line 28
        if not qs:  # lines 29–31
            del domains[d]
    return list(selected.values())


def select(
    ablation: Ablation,
    *,
    quality_pool: Sequence[S1Example],
    difficulty_pool: Sequence[S1Example],
    n: int = 1000,
    seed: int = 0,
    preselect_pool: Literal["quality_filtered", "difficulty_filtered"] = "quality_filtered",
) -> list[S1Example]:
    """s1K or one of the Table B.11 ablations (App. B.4.3).

    * ``s1k``: Algorithm 2 on the difficulty-filtered pool;
    * ``random`` (1K-random): uniform over the quality-filtered pool ("high-quality reasoning chains",
      App. B.4.3; DECISIONS D-S1-5);
    * ``diverse`` (1K-diverse): uniform domain, then uniform question — no difficulty signal;
    * ``longest`` (1K-longest): the ``n`` longest traces;
    * ``full`` (59K-full): everything that passed the quality filter.
    """
    rng = random.Random(derive_seed(seed, "s1-ablation", ablation))
    if ablation == "s1k":
        pre = quality_pool if preselect_pool == "quality_filtered" else difficulty_pool
        return algorithm2(difficulty_pool, n, seed=seed, preselect_from=pre)
    if ablation == "random":
        if len(quality_pool) < n:
            raise SelectionError("quality pool smaller than n")
        return rng.sample(sorted(quality_pool, key=lambda q: q.id), n)
    if ablation == "diverse":
        return algorithm2(quality_pool, n, seed=seed, preselect_from=[], length_weighting=False)
    if ablation == "longest":
        return sorted(quality_pool, key=lambda q: (-_length(q), q.id))[:n]
    if ablation == "full":
        return list(quality_pool)
    raise SelectionError(f"unknown ablation {ablation!r}")
