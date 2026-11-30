"""Mixture-of-exponentials fit of the EntiGraph scaling curve (thesis §2.7.3, Ap. A.5.1).

The thesis approximates the infinite sum of Eq. (2.2) with three terms and fits (Ap. A.5.1, L4489–4507)::

    y(x) = a − b1·r1^x − b2·r2^x − b3·r3^x

where ``x`` is the number of EntiGraph tokens in millions and ``y`` the QuALITY QA accuracy (in %), "using the
non-linear least squares method implemented by Virtanen et al. [2020]" (SciPy). Its result is
:data:`THESIS_FIT`. The initial guess, bounds and number of restarts are not in the thesis ("We provide the
implementation in our code release", L4509), so the procedure below is our own:

* parametrisation ``r_i = exp(−κ_i)`` with ``κ_i ≥ 0`` and ``b_i ≥ 0`` (so ``0 < r_i ≤ 1``), ``a`` free, with
  the analytic Jacobian;
* deterministic multi-start: every combination of ``n_terms`` time scales ``1/κ`` from a log grid spanning the
  data's ``x`` range is scored after solving the (linear) bounded least-squares problem in ``(a, b)``; the
  best starts are refined with :func:`scipy.optimize.curve_fit` (``method="trf"``) and the lowest SSE wins;
* components are reported sorted by ``r`` in decreasing order (slowest first), as in the thesis.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeWarning, curve_fit, lsq_linear

FloatArray = NDArray[np.float64]

__all__ = [
    "THESIS_FIT",
    "THESIS_FIT_SOURCE",
    "THESIS_MAX_TOKENS_M",
    "MixtureExpFit",
    "MixtureExpParams",
    "fit_mixture_exp",
]


@dataclass(frozen=True)
class MixtureExpParams:
    """Parameters of ``y(x) = a − Σ_i b_i·r_i^x``."""

    a: float
    b: tuple[float, ...]
    r: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.b) != len(self.r) or not self.b:
            raise ValueError("b and r must be non-empty and have the same length")

    @property
    def n_terms(self) -> int:
        return len(self.b)

    def predict(self, x: ArrayLike) -> FloatArray:
        x_arr = np.asarray(x, dtype=np.float64)
        y = np.full_like(x_arr, self.a)
        for bi, ri in zip(self.b, self.r, strict=True):
            y -= bi * np.power(ri, x_arr)
        return y

    def to_vector(self) -> FloatArray:
        """``[a, b1, …, bK, r1, …, rK]``: the order used by covariances and standard errors."""
        return np.array([self.a, *self.b, *self.r], dtype=np.float64)


# Ap. A.5.1 (memoria.txt L4507, thesis p.89; checked on the rendered page):
# y(x) = 64.5456 − 13.8352 × (0.9989)^x − 8.4705 × (0.8961)^x − 3.932 × (0.0546)^x.
THESIS_FIT = MixtureExpParams(a=64.5456, b=(13.8352, 8.4705, 3.932), r=(0.9989, 0.8961, 0.0546))
THESIS_FIT_SOURCE = "Ap. A.5.1, memoria.txt L4507 (thesis p.89)"
# §2.7.3 (L1832–1833): the fit covers "the empirical scaling trend of EntiGraph CPT accuracy up to 455M
# synthetic tokens" (Fig. 2.6, whose x axis starts at 10⁻¹ M).
THESIS_MAX_TOKENS_M = 455.0


@dataclass(frozen=True, eq=False)
class MixtureExpFit:
    """Result of :func:`fit_mixture_exp`.

    ``covariance``/``stderr`` refer to :meth:`MixtureExpParams.to_vector` order (``r`` obtained from the
    fitted ``κ`` by the delta method); ``None`` when SciPy cannot estimate them (e.g. a degenerate fit).
    """

    params: MixtureExpParams
    covariance: FloatArray | None
    stderr: FloatArray | None
    rmse: float
    n_points: int

    def predict(self, x: ArrayLike) -> FloatArray:
        return self.params.predict(x)


def _model(x: FloatArray, *theta: float) -> FloatArray:
    k = (len(theta) - 1) // 2
    y = np.full_like(x, theta[0])
    for bi, ki in zip(theta[1 : 1 + k], theta[1 + k :], strict=True):
        y -= bi * np.exp(-ki * x)
    return y


def _jac(x: FloatArray, *theta: float) -> FloatArray:
    k = (len(theta) - 1) // 2
    jac = np.empty((x.size, 1 + 2 * k))
    jac[:, 0] = 1.0
    for i, (bi, ki) in enumerate(zip(theta[1 : 1 + k], theta[1 + k :], strict=True)):
        e = np.exp(-ki * x)
        jac[:, 1 + i] = -e
        jac[:, 1 + k + i] = bi * x * e
    return jac


def _linear_start(
    x: FloatArray, y: FloatArray, w: FloatArray, kappa: tuple[float, ...]
) -> tuple[float, FloatArray]:
    """Best ``(a, b ≥ 0)`` for fixed rates; returns ``(weighted SSE, θ)``."""
    design = np.column_stack([np.ones_like(x), *(-np.exp(-k * x) for k in kappa)])
    k = len(kappa)
    res = lsq_linear(
        design * w[:, None],
        y * w,
        bounds=(np.r_[-np.inf, np.zeros(k)], np.full(k + 1, np.inf)),
        method="bvls",
    )
    theta = np.r_[res.x, np.asarray(kappa)]
    return float(np.sum((res.fun) ** 2)), theta


def fit_mixture_exp(
    x: ArrayLike,
    y: ArrayLike,
    *,
    n_terms: int = 3,
    sigma: ArrayLike | None = None,
    n_grid: int = 12,
    n_refine: int = 6,
    max_nfev: int = 20_000,
) -> MixtureExpFit:
    """Fit ``y(x) = a − Σ_{i≤n_terms} b_i·r_i^x`` by non-linear least squares (Ap. A.5.1, L4499–4504).

    ``x`` must be non-negative (tokens in millions in the thesis). ``sigma`` are optional per-point standard
    deviations passed to :func:`scipy.optimize.curve_fit` (``absolute_sigma=False``). The search is
    deterministic (see the module docstring): ``n_grid`` time scales, ``n_refine`` refined starts.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x and y must have the same length, got {x_arr.size} and {y_arr.size}")
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")
    n_params = 1 + 2 * n_terms
    if x_arr.size < n_params:
        raise ValueError(f"need at least {n_params} points for {n_terms} terms, got {x_arr.size}")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))) or np.any(x_arr < 0):
        raise ValueError("x must be finite and non-negative, y finite")
    if n_grid < n_terms or n_refine < 1:
        raise ValueError("need n_grid >= n_terms and n_refine >= 1")
    sig = None if sigma is None else np.broadcast_to(np.asarray(sigma, dtype=np.float64), x_arr.shape)
    if sig is not None and np.any(sig <= 0):
        raise ValueError("sigma must be positive")
    w = np.ones_like(x_arr) if sig is None else 1.0 / sig

    # Time scales 1/κ from a third of the smallest positive x to ten times the largest x.
    x_pos = x_arr[x_arr > 0]
    lo = float(x_pos.min()) / 3.0 if x_pos.size else 1.0
    hi = 10.0 * float(x_arr.max()) if x_arr.max() > 0 else 10.0
    taus = np.geomspace(lo, max(hi, 10.0 * lo), n_grid)
    starts = sorted(
        (
            _linear_start(x_arr, y_arr, w, tuple(1.0 / taus[list(c)]))
            for c in itertools.combinations(range(n_grid), n_terms)
        ),
        key=lambda item: item[0],
    )[:n_refine]

    lower = np.r_[-np.inf, np.zeros(2 * n_terms)]
    upper = np.full(n_params, np.inf)
    best: tuple[float, FloatArray, FloatArray | None] | None = None
    for _, theta0 in starts:
        # Strictly feasible start: trf moves away from active bounds poorly when b_i starts at exactly 0.
        theta0 = theta0.copy()
        scale = max(1.0, float(np.max(np.abs(y_arr))))
        theta0[1 : 1 + n_terms] = np.maximum(theta0[1 : 1 + n_terms], 1e-6 * scale)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                popt, pcov = curve_fit(
                    _model,
                    x_arr,
                    y_arr,
                    p0=theta0,
                    sigma=sig,
                    bounds=(lower, upper),
                    method="trf",
                    jac=_jac,
                    x_scale="jac",
                    ftol=1e-15,
                    xtol=1e-15,
                    gtol=1e-15,
                    max_nfev=max_nfev,
                )
        except (RuntimeError, ValueError):  # no convergence from this start
            continue
        sse = float(np.sum(((y_arr - _model(x_arr, *popt)) * w) ** 2))
        if best is None or sse < best[0]:
            cov = np.asarray(pcov, dtype=np.float64) if np.all(np.isfinite(pcov)) else None
            best = (sse, np.asarray(popt, dtype=np.float64), cov)
    if best is None:
        raise RuntimeError("mixture-of-exponentials fit did not converge from any start")
    _, theta, cov_theta = best

    # θ = (a, b, κ) → (a, b, r) with r = exp(−κ); sort components by r, slowest decay first.
    a = float(theta[0])
    b = theta[1 : 1 + n_terms]
    r = np.exp(-theta[1 + n_terms :])
    order = np.argsort(-r, kind="stable")
    params = MixtureExpParams(a=a, b=tuple(float(v) for v in b[order]), r=tuple(float(v) for v in r[order]))
    covariance = stderr = None
    if cov_theta is not None:
        jac = np.diag(np.r_[np.ones(1 + n_terms), -r])  # dr/dκ = −r
        cov_phi = jac @ cov_theta @ jac.T
        perm = np.r_[0, 1 + order, 1 + n_terms + order]
        covariance = cov_phi[np.ix_(perm, perm)]
        stderr = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    residuals = y_arr - params.predict(x_arr)
    rmse = math.sqrt(float(np.mean(residuals**2)))
    return MixtureExpFit(
        params=params, covariance=covariance, stderr=stderr, rmse=rmse, n_points=int(x_arr.size)
    )
