"""Learning-rate schedules as multipliers of the peak learning rate."""

from __future__ import annotations

import math
from collections.abc import Callable


def lr_multiplier(
    kind: str, *, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float = 0.0
) -> Callable[[int], float]:
    """Return ``f(step) -> lr / peak_lr`` for ``step`` in ``[0, total_steps)``.

    * warmup: linear from ``1/warmup`` to 1 over ``warmup_steps`` steps;
    * ``cosine``: from peak to ``min_lr`` over the remaining steps;
    * ``linear``: linear decay from peak to ``min_lr``;
    * ``constant``: stays at peak after warmup (SBP synthesizer-tuning, §3.3.2: constant 5e-6).
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    floor = min_lr / peak_lr
    decay_steps = max(1, total_steps - warmup_steps)

    def f(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if kind == "constant":
            return 1.0
        progress = min(1.0, (step - warmup_steps + 1) / decay_steps)
        if kind == "cosine":
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        if kind == "linear":
            return floor + (1.0 - floor) * (1.0 - progress)
        raise ValueError(f"unknown schedule {kind!r}")

    return f
