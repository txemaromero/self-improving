"""Synthetic question pool for ``smoke`` runs.

Arithmetic word problems with integer answers, spread over Table B.13 source names (including AIME, GPQA
and MATH, which Algorithm 2's pre-selection looks at). A few questions carry formatting problems that the
quality filter must catch. Nothing here is real data.
"""

from __future__ import annotations

import random

from csia.core.repro import derive_seed
from csia.s1.data.schema import S1Example

# (source, weight, cot_type) — proportions loosely follow Table B.13, with AIME/GPQA over-represented so the
# pre-selection stage has something to select at smoke scale.
_MIX = [
    ("NuminaMATH", 0.40, "math"),
    ("MATH", 0.20, "math"),
    ("OlympicArena", 0.08, "math"),
    ("OmniMath", 0.08, "math"),
    ("AIME", 0.07, "math"),
    ("GPQA", 0.07, "science"),
    ("xword", 0.05, "crossword"),
    ("SciEval", 0.05, "science"),
]
_BROKEN = [
    "As shown in the figure below, ",
    "![diagram](figure1.png) ",
    "1. First part.\n3. Second part.\n",
]


def synthetic_pool(n: int = 200, seed: int = 0, broken_fraction: float = 0.05) -> list[S1Example]:
    rng = random.Random(derive_seed(seed, "s1-synthetic-pool"))
    names = [m[0] for m in _MIX]
    weights = [m[1] for m in _MIX]
    cot = {m[0]: m[2] for m in _MIX}
    out = []
    for i in range(n):
        src = rng.choices(names, weights=weights, k=1)[0]
        a, b, c = rng.randint(2, 40), rng.randint(2, 40), rng.randint(1, 500)
        q = f"Problem {i}: compute ({a} * {b}) + {c}. Give the final integer."
        if rng.random() < broken_fraction:
            q = rng.choice(_BROKEN) + q
        out.append(
            S1Example(
                question=q,
                solution=str(a * b + c),
                source=src,
                cot_type=cot[src],
                metadata={"synthetic": True, "a": a, "b": b, "c": c},
            )
        )
    return out
