"""Majority voting (parallel test-time scaling baseline, Fig. 4.5b)."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Hashable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)


def majority_vote(answers: Sequence[T | None], *, seed: int = 0) -> T | None:
    """Most frequent non-None answer; ties broken uniformly at random with a fixed seed."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None
    top = max(counts.values())
    winners = sorted((a for a, c in counts.items() if c == top), key=repr)
    return winners[0] if len(winners) == 1 else random.Random(seed).choice(winners)


def random_valid_choice(answers: Sequence[T | None], *, seed: int = 0) -> T | None:
    """QuALITY protocol (§2.4.2): pick ONE valid sample uniformly at random (not a majority vote)."""
    valid = [a for a in answers if a is not None]
    return random.Random(seed).choice(valid) if valid else None
