"""Analytical results for the EntiGraph toy model (thesis §2.7.2–§2.7.3, Ap. A.5).

* Definition 2 and Theorem 1 (memoria.txt L1780–1789; checked on the rendered page, thesis p.28):
  ``C_λ = (1 − ρ(λ))²``, ``C_LB = 1 − 1/(V(V−1))``, ``C_UB = 1 − (1+ε) log V / (V(V−1) log λ)`` and, for any
  ``t ≥ 1`` and ``ε > 0``, with probability → 1 as ``V → ∞``::

      (p + C_λ(1 − C_LB^t))(1 − ε) ≤ Acc(M_t) ≤ (p + C_λ(1 − C_UB^t))(1 + ε)

  The ``(1 ± ε)`` factor multiplies the whole bracket, ``p`` included (DECISIONS D-EG-1; the last lines of the
  proof in Ap. A.5, L4288–4307, agree).
* Eq. (2.2) / Ap. A.5 (L1817–1823, L4364–4372): the mixture-of-exponentials form
  ``Acc(M_t) ∼ p + C(1 − Σ_k µ(k)(1 − a_k)^t)``.
* Ap. A.5 (L4346–4362): its Erdős–Rényi instance obtained from a Poisson(λ) branching-process approximation,
  ``Acc(M_t) ∼ p + C_λ(1 − Σ_ℓ (λ−1)/λ^{ℓ+1} Σ_k p_ℓ(k)(1 − k/(V(V−1)))^t)``.

Logarithms are natural; ``log V / log λ`` is base-independent anyway.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]

__all__ = [
    "C_LB",
    "C_UB",
    "C_lambda",
    "TheoremBounds",
    "bounds",
    "branching_process_accuracy",
    "extinction_probability",
    "mixture_of_exponentials",
    "progeny_distribution",
    "survival_probability",
]


# --------------------------------------------------------------------------- Definition 2


def survival_probability(lam: float) -> float:
    """``1 − ρ(λ)``: probability that a Poisson(λ) Galton–Watson process survives forever.

    ``ρ(λ)`` is the smallest solution in [0, 1] of ``ρ = exp(λ(ρ − 1))`` (Definition 2, L1780–1783). Writing
    ``u = 1 − ρ`` the equation becomes ``u = 1 − exp(−λu)``, whose largest root in [0, 1] is solved here
    directly, which keeps full relative precision near criticality (λ → 1⁺) where ``ρ`` is close to 1.
    For ``λ ≤ 1`` the only root is ``u = 0`` (extinction is certain).
    """
    if not math.isfinite(lam) or lam < 0:
        raise ValueError(f"lambda must be a finite non-negative number, got {lam!r}")
    if lam <= 1.0:
        return 0.0

    def h(u: float) -> float:
        return -math.expm1(-lam * u) - u

    if h(1.0) >= 0.0:  # exp(−λ) underflows: u = 1 to double precision
        return 1.0
    # h is concave with h(0) = 0, h'(0) = λ − 1 > 0, maximised at u* = log(λ)/λ where
    # h(u*) = (λ − 1 − log λ)/λ > 0, and h(1) = −exp(−λ) < 0: the positive root is bracketed by [u*, 1].
    u_star = math.log(lam) / lam
    if h(u_star) <= 0.0:  # pragma: no cover - only when λ − 1 is below ~1e-8 (underflow of (λ−1)²)
        return 2.0 * (lam - 1.0) / (lam * lam)  # leading order of the root as λ → 1⁺
    root = brentq(h, u_star, 1.0, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=200)
    return float(root)


def extinction_probability(lam: float) -> float:
    """``ρ(λ)``, extinction probability of a Poisson(λ) branching process (Definition 2, L1780–1783).

    Smallest root in [0, 1] of ``ρ = exp(λ(ρ − 1))``; equals 1 for ``λ ≤ 1``.
    """
    return 1.0 - survival_probability(lam)


def C_lambda(lam: float) -> float:
    """``C_λ = (1 − ρ(λ))²`` (Definition 2, L1780): limiting density of giant-component pairs."""
    return survival_probability(lam) ** 2


def _check_V(V: int) -> None:
    if V < 2:
        raise ValueError(f"need at least two entities, got V={V}")


def _x_lb(V: int) -> float:
    return 1.0 / (V * (V - 1))


def _x_ub(V: int, lam: float, eps: float) -> float:
    if not lam > 1.0:
        raise ValueError(f"C_UB needs lambda > 1 (§2.7.1 assumes p = λ/V with λ > 1), got {lam!r}")
    if eps < 0:
        raise ValueError(f"eps must be non-negative, got {eps!r}")
    x = (1.0 + eps) * math.log(V) / (V * (V - 1) * math.log(lam))
    if x >= 1.0:
        raise ValueError(
            f"C_UB = 1 - {x:.4g} <= 0 for V={V}, lambda={lam}, eps={eps}: the bound is vacuous outside "
            "the asymptotic regime of Theorem 1"
        )
    return x


def C_LB(V: int) -> float:
    """``C_LB = 1 − 1/(V(V−1))`` (Definition 2, L1784)."""
    _check_V(V)
    return 1.0 - _x_lb(V)


def C_UB(V: int, lam: float, eps: float) -> float:
    """``C_UB = 1 − (1+ε) log V / (V(V−1) log λ)`` (Definition 2, L1784–1785; checked on the rendered page).

    Theorem 1 holds for any ``ε > 0``; ``eps = 0`` is accepted to evaluate the limiting envelope.
    """
    _check_V(V)
    return 1.0 - _x_ub(V, lam, eps)


# --------------------------------------------------------------------------- Theorem 1


class TheoremBounds(NamedTuple):
    """Lower and upper envelopes of Theorem 1, evaluated on a grid of ``t``."""

    lower: FloatArray
    upper: FloatArray


def _one_minus_pow(x: float, t: FloatArray) -> FloatArray:
    """``1 − (1 − x)^t`` computed as ``−expm1(t·log1p(−x))`` (accurate for tiny ``x``), ``0 ≤ x < 1``."""
    return -np.expm1(t * math.log1p(-x))


def bounds(t: ArrayLike, V: int, p: float, eps: float) -> TheoremBounds:
    """Theorem 1 (L1787–1789, DECISIONS D-EG-1): envelopes of ``Acc(M_t)`` with ``λ = pV``.

    ``lower = (p + C_λ(1 − C_LB^t))(1 − ε)`` and ``upper = (p + C_λ(1 − C_UB^t))(1 + ε)``.

    The theorem is asymptotic (``V → ∞``, with probability → 1, for ``t ≥ 1``); for finite ``V`` these are the
    formulas evaluated at that ``V``, not guaranteed inequalities. ``t = 0`` is accepted and gives
    ``p(1 ± ε)``.
    """
    _check_V(V)
    if not 0.0 < p <= 1.0:
        raise ValueError(f"p must be in (0, 1], got {p!r}")
    lam = p * V
    x_ub = _x_ub(V, lam, eps)  # also validates λ > 1 and ε ≥ 0
    t_arr = np.asarray(t, dtype=np.float64)
    if np.any(t_arr < 0):
        raise ValueError("t must be non-negative")
    c = C_lambda(lam)
    lower = (p + c * _one_minus_pow(_x_lb(V), t_arr)) * (1.0 - eps)
    upper = (p + c * _one_minus_pow(x_ub, t_arr)) * (1.0 + eps)
    return TheoremBounds(lower=np.asarray(lower, dtype=np.float64), upper=np.asarray(upper, dtype=np.float64))


# --------------------------------------------------------------------------- Eq. (2.2)


def mixture_of_exponentials(t: ArrayLike, p: float, C: float, mu: ArrayLike, a: ArrayLike) -> FloatArray:
    """Eq. (2.2) (L1817–1823; general form in Ap. A.5, L4364–4372): ``p + C(1 − Σ_k µ(k)(1 − a_k)^t)``.

    ``mu`` are the mixture weights µ(k) (non-negative, summing to at most 1; a deficit is mass that is never
    added, i.e. a component with ``a_k = 0``) and ``a`` the per-step probabilities ``a_k ∈ [0, 1]``. In the
    toy model ``a_k = k/(V(V−1))``, where ``k`` is the number of BFS-tree descendants of the target (Ap. A.5).
    """
    t_arr = np.asarray(t, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    if mu_arr.shape != a_arr.shape:
        raise ValueError(f"mu and a must have the same length, got {mu_arr.shape} and {a_arr.shape}")
    if np.any(mu_arr < 0) or mu_arr.sum() > 1.0 + 1e-9:
        raise ValueError("mu must be non-negative and sum to at most 1")
    if np.any((a_arr < 0) | (a_arr > 1)):
        raise ValueError("a must lie in [0, 1]")
    if np.any(t_arr < 0):
        raise ValueError("t must be non-negative")
    # Σ_k µ(k)(1 − (1 − a_k)^t), one component at a time to keep memory at O(len(t)).
    added = np.zeros_like(t_arr)
    for w, ak in zip(mu_arr, a_arr, strict=True):
        if w == 0.0 or ak == 0.0:
            continue
        if ak >= 1.0:
            added += w * (t_arr > 0)
        else:
            added += w * _one_minus_pow(float(ak), t_arr)
    return np.asarray(p + C * added, dtype=np.float64)


# --------------------------------------------------------------------------- Branching-process approximation


def progeny_distribution(lam: float, generations: int, kmax: int) -> FloatArray:
    """Law of the total progeny ``Y_n = Σ_{i=0}^{n} Z_i`` of a Poisson(λ) Galton–Watson tree.

    Definitions of ``Z_n`` and ``Y_n`` in Ap. A.5 (L4317–4330).

    Returns ``P[Y_n = k]`` for ``k = 0..kmax`` (``P[Y_n = 0] = 0`` since ``Z_0 = 1``); the mass of
    ``{Y_n > kmax}`` is lumped at ``k = kmax``.
    """
    if generations < 0 or kmax < 1:
        raise ValueError("need generations >= 0 and kmax >= 1")
    if not math.isfinite(lam) or lam < 0:
        raise ValueError(f"lambda must be a finite non-negative number, got {lam!r}")
    dist = np.zeros(kmax + 1)
    dist[1] = 1.0  # Y_0 = Z_0 = 1
    for _ in range(generations):
        dist = _next_progeny(dist, lam, kmax)
    return dist


def branching_process_accuracy(
    t: ArrayLike,
    V: int,
    lam: float,
    *,
    max_level: int | None = None,
    kmax: int | None = None,
) -> FloatArray:
    """Erdős–Rényi mixture-of-exponentials approximation of Ap. A.5 (L4346–4362, thesis p.86).

    ``Acc(M_t) ∼ p + C_λ(1 − Σ_{ℓ≥0} (λ−1)/λ^{ℓ+1} Σ_{k≥1} p_ℓ(k)(1 − k/(V(V−1)))^t)`` with ``p = λ/V`` and
    ``p_ℓ(k) = P[Y_ℓ = k]`` the law of the number of descendants (itself included) of a vertex ``ℓ`` levels
    above the leaves of the Galton–Watson tree, i.e. the total progeny of ``ℓ`` generations.

    The thesis writes infinite sums. Implementation choices (not in the thesis):

    * ``kmax`` (default ``V − 1``): a target ``j ≠ i`` has at most ``V − 1`` descendants in a BFS tree of
      ``M0``, so ``p_ℓ`` is truncated there, with the tail mass lumped at ``kmax``.
    * ``max_level`` (default: the smallest ``ℓ`` with ``λ^{−(ℓ+1)} < 1e−12``): levels beyond it are given the
      residual weight ``λ^{−(max_level+1)}`` with the law ``p_{max_level}``.
    """
    _check_V(V)
    if not lam > 1.0:
        raise ValueError(f"the approximation needs lambda > 1, got {lam!r}")
    n_pairs = V * (V - 1)
    kmax = V - 1 if kmax is None else kmax
    if not 1 <= kmax <= n_pairs:
        raise ValueError(f"kmax must be in [1, V(V-1)], got {kmax}")
    if max_level is None:
        max_level = max(0, math.ceil(12 * math.log(10) / math.log(lam)) - 1)
    if max_level < 0:
        raise ValueError("max_level must be >= 0")
    # µ(k) = Σ_ℓ w_ℓ p_ℓ(k), w_ℓ = (λ−1)/λ^{ℓ+1}; the tail Σ_{ℓ>L} w_ℓ = λ^{−(L+1)} goes to level L.
    mu = np.zeros(kmax + 1)
    dist = np.zeros(kmax + 1)
    dist[1] = 1.0
    for level in range(max_level + 1):
        if level > 0:
            dist = _next_progeny(dist, lam, kmax)
        w = (lam - 1.0) / lam ** (level + 1)
        if level == max_level:
            w += lam ** -(max_level + 1)
        mu += w * dist
    k = np.arange(kmax + 1, dtype=np.float64)
    return mixture_of_exponentials(t, lam / V, C_lambda(lam), mu[1:], k[1:] / n_pairs)


def _next_progeny(dist: FloatArray, lam: float, kmax: int) -> FloatArray:
    """Law of ``Y_n = 1 + Σ_{i=1}^{X} Y_{n−1}^{(i)}``, ``X ~ Poisson(λ)``, given the law ``dist`` of Y_{n−1}.

    Panjer's recursion for the compound Poisson sum ``S``: ``P[S = 0] = e^{−λ}`` and
    ``P[S = n] = (λ/n) Σ_{j=1}^{n} j P[Y_{n−1} = j] P[S = n − j]``, truncated at ``S ≤ kmax − 1``; the missing
    mass (``Y_n ≥ kmax``) is lumped at ``kmax``.
    """
    jw = np.arange(kmax, dtype=np.float64) * dist[:kmax]
    s = np.zeros(kmax)
    s[0] = math.exp(-lam)
    for n in range(1, kmax):
        s[n] = lam / n * float(np.dot(jw[1 : n + 1], s[n - 1 :: -1]))
    new = np.zeros(kmax + 1)
    new[1:] = s
    new[kmax] += max(0.0, 1.0 - float(new.sum()))
    return new
