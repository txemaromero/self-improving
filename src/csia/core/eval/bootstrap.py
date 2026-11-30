"""Bootstrap confidence intervals.

Table B.11 of the thesis reports, for each data ablation, a 95% interval of the *difference* to s1K
obtained by paired bootstrap; the default is 10,000 resamples.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Stat = Callable[[npt.NDArray[np.float64]], float]


def _mean(x: npt.NDArray[np.float64]) -> float:
    return float(np.mean(x))


@dataclass(frozen=True)
class CI:
    estimate: float
    low: float
    high: float
    level: float
    n_resamples: int

    def as_tuple(self) -> tuple[float, float, float]:
        return self.estimate, self.low, self.high

    def __str__(self) -> str:
        return f"{self.estimate:.4f} [{self.low:.4f}, {self.high:.4f}] ({self.level:.0%} CI)"


def bootstrap_ci(
    values: Sequence[float] | npt.ArrayLike,
    *,
    stat: Stat = _mean,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> CI:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("values must be a non-empty 1-D array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    stats = np.array([stat(x[row]) for row in idx]) if stat is not _mean else x[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(stats, [alpha, 1.0 - alpha])
    return CI(stat(x), float(low), float(high), level, n_resamples)


def paired_bootstrap_diff(
    a: Sequence[float] | npt.ArrayLike,
    b: Sequence[float] | npt.ArrayLike,
    *,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> CI:
    """CI of mean(a) - mean(b) resampling the *same* items for both systems (paired design)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.ndim != 1 or xa.size == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of the same length (one score per item)")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, xa.size, size=(n_resamples, xa.size))
    diffs = xa[idx].mean(axis=1) - xb[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(diffs, [alpha, 1.0 - alpha])
    return CI(float(xa.mean() - xb.mean()), float(low), float(high), level, n_resamples)
