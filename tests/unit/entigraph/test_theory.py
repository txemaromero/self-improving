"""Tests for csia.entigraph.theory (thesis §2.7, Ap. A.5)."""

from __future__ import annotations

import itertools
import math
from collections import deque

import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path
from scipy.special import lambertw

from csia.entigraph.theory import (
    C_LB,
    C_UB,
    FIG_A3_DIGITISED,
    FIG_A3_P,
    FIG_A3_REGIMES,
    FIG_A3_STEPS,
    FIG_A3_V,
    THESIS_FIT,
    THESIS_MAX_TOKENS_M,
    C_lambda,
    accuracy_curve,
    accuracy_curve_current_graph,
    bfs_forest,
    bounds,
    branching_process_accuracy,
    empirical_mixture,
    exact_accuracy,
    extinction_probability,
    figure_a3,
    fit_mixture_exp,
    mixture_of_exponentials,
    progeny_distribution,
    sample_graph,
    sample_pairs,
    simulate,
)

# ----------------------------------------------------------------------------- Definition 2


@pytest.mark.parametrize("lam", [1.05, 1.5, 2.0, 3.0, 5.0, 10.0, 40.0])
def test_extinction_probability_is_the_smallest_fixed_point(lam: float) -> None:
    rho = extinction_probability(lam)
    assert 0.0 <= rho < 1.0
    assert rho == pytest.approx(math.exp(lam * (rho - 1.0)), abs=1e-13)
    # Smallest root: f(x) = exp(λ(x − 1)) − x is strictly positive on [0, ρ).
    grid = np.linspace(0.0, rho, 2001)[:-1]
    assert np.all(np.exp(lam * (grid - 1.0)) - grid > 0)
    # Independent closed form ρ = −W₀(−λe^{−λ})/λ (principal branch of Lambert W).
    assert rho == pytest.approx(float(-lambertw(-lam * math.exp(-lam)).real / lam), abs=1e-10)


@pytest.mark.parametrize("lam", [0.0, 0.3, 0.999, 1.0])
def test_extinction_probability_is_one_when_not_supercritical(lam: float) -> None:
    assert extinction_probability(lam) == 1.0
    assert C_lambda(lam) == 0.0


def test_extinction_probability_near_criticality_and_errors() -> None:
    # ρ = 1 − 2(λ − 1) + O((λ − 1)²) as λ → 1⁺.
    assert 1.0 - extinction_probability(1.0 + 1e-6) == pytest.approx(2e-6, rel=1e-5)
    with pytest.raises(ValueError):
        extinction_probability(-1.0)
    with pytest.raises(ValueError):
        extinction_probability(float("nan"))


def test_fig_a3_constants_recomputed() -> None:
    # DECISIONS D-EG-1 lists ρ ≈ 0.059520 and C_λ ≈ 0.884502 for V = 100, p = 0.03 (λ = 3) as values to
    # recompute; they agree to the 6 printed digits.
    lam = FIG_A3_P * FIG_A3_V
    assert lam == pytest.approx(3.0)
    assert extinction_probability(lam) == pytest.approx(0.0595202093, abs=1e-10)
    assert C_lambda(lam) == pytest.approx(0.8845022367, abs=1e-10)
    assert extinction_probability(lam) == pytest.approx(0.059520, abs=5e-7)
    assert C_lambda(lam) == pytest.approx(0.884502, abs=5e-7)
    assert FIG_A3_P + C_lambda(lam) == pytest.approx(0.9145, abs=5e-5)


def test_c_lb_and_c_ub() -> None:
    # docs/verification/entigraph.md note 20: log V / log λ = 4.191807, C_LB = 0.999898990, C_UB =
    # 0.999534244.
    assert C_LB(100) == pytest.approx(1.0 - 1.0 / 9900.0, abs=1e-15)
    assert C_LB(100) == pytest.approx(0.999898990, abs=5e-10)
    assert C_UB(100, 3.0, 0.1) == pytest.approx(1.0 - 1.1 * math.log(100) / (9900 * math.log(3)), abs=1e-15)
    assert C_UB(100, 3.0, 0.1) == pytest.approx(0.999534244, abs=5e-10)
    # log V / log λ is base-independent.
    assert math.log(100) / math.log(3) == pytest.approx(math.log10(100) / math.log10(3))
    with pytest.raises(ValueError):
        C_UB(100, 1.0, 0.1)  # §2.7.1 assumes λ > 1
    with pytest.raises(ValueError):
        C_UB(100, 3.0, -0.1)
    with pytest.raises(ValueError):
        C_UB(3, 1.01, 0.1)  # (1+ε) log V / (V(V−1) log λ) ≥ 1: vacuous
    with pytest.raises(ValueError):
        C_LB(1)


# ----------------------------------------------------------------------------- Theorem 1


def test_bounds_are_ordered_monotone_and_use_the_thesis_parenthesisation() -> None:
    V, p, eps = 100, 0.03, 0.1
    t = np.unique(np.r_[0, np.geomspace(1, 1e7, 400).astype(np.int64)])
    lower, upper = bounds(t, V, p, eps)
    assert np.all(lower <= upper)
    assert np.all(np.diff(lower) >= 0) and np.all(np.diff(upper) >= 0)
    assert np.all(np.diff(lower)[:50] > 0)
    c = C_lambda(p * V)
    # DECISIONS D-EG-1: (1 ± ε) multiplies the whole bracket, so at t = 0 the bounds are p(1 ± ε), not p.
    assert lower[0] == pytest.approx(p * (1 - eps)) and upper[0] == pytest.approx(p * (1 + eps))
    assert lower[-1] == pytest.approx((p + c) * (1 - eps), rel=1e-9)
    assert upper[-1] == pytest.approx((p + c) * (1 + eps), rel=1e-9)
    t1 = np.array([1.0, 2500.0])
    lo, up = bounds(t1, V, p, eps)
    np.testing.assert_allclose(lo, (p + c * (1 - C_LB(V) ** t1)) * (1 - eps), rtol=1e-12)
    np.testing.assert_allclose(up, (p + c * (1 - C_UB(V, p * V, eps) ** t1)) * (1 + eps), rtol=1e-12)


def test_bounds_validation() -> None:
    with pytest.raises(ValueError):
        bounds([1, 2], 100, 0.01, 0.1)  # λ = 1
    with pytest.raises(ValueError):
        bounds([-1], 100, 0.03, 0.1)
    with pytest.raises(ValueError):
        bounds([1], 100, 0.0, 0.1)


def test_mixture_of_exponentials() -> None:
    t = np.array([0.0, 1.0, 10.0, 1e3])
    np.testing.assert_allclose(mixture_of_exponentials(t, 0.1, 0.5, [1.0], [0.01]), 0.1 + 0.5 * (1 - 0.99**t))
    two = mixture_of_exponentials(t, 0.0, 1.0, [0.25, 0.75], [0.5, 1.0])
    np.testing.assert_allclose(two, 0.25 * (1 - 0.5**t) + 0.75 * (t > 0))
    with pytest.raises(ValueError):
        mixture_of_exponentials(t, 0.0, 1.0, [0.6, 0.6], [0.1, 0.2])
    with pytest.raises(ValueError):
        mixture_of_exponentials(t, 0.0, 1.0, [1.0], [1.5])


def test_progeny_distribution() -> None:
    lam = 3.0
    for n in range(4):
        dist = progeny_distribution(lam, n, kmax=2000)
        assert dist.sum() == pytest.approx(1.0, abs=1e-12)
        assert dist[0] == 0.0
        mean = float(np.dot(np.arange(dist.size), dist))
        assert mean == pytest.approx(sum(lam**i for i in range(n + 1)), rel=1e-6)  # E[Y_n] = Σ_{i≤n} λ^i
    # Subcritical total progeny has mean 1/(1 − λ).
    dist = progeny_distribution(0.5, 60, kmax=400)
    assert float(np.dot(np.arange(dist.size), dist)) == pytest.approx(2.0, rel=1e-6)
    # The truncated tail is lumped at kmax.
    assert progeny_distribution(3.0, 10, kmax=20).sum() == pytest.approx(1.0)


# ----------------------------------------------------------------------------- toy model: graph and BFS


def _fifo_bfs(adj: np.ndarray, root: int) -> tuple[np.ndarray, np.ndarray]:
    """Textbook BFS: FIFO queue, out-neighbours scanned in increasing index."""
    V = adj.shape[0]
    parent = np.full(V, -1)
    depth = np.full(V, -1)
    depth[root] = 0
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in np.flatnonzero(adj[u]):
            if depth[v] < 0:
                depth[v] = depth[u] + 1
                parent[v] = u
                queue.append(v)
    return parent, depth


def _literal_simulation(m0: np.ndarray, xs: np.ndarray, ys: np.ndarray, *, on_current: bool) -> np.ndarray:
    """§2.7.1 transcribed step by step: BFS from x_t, add (x_t, z^i) and (x_t, y_t) along the found path."""
    known = m0.copy()
    out = [known.sum()]
    for x, y in zip(xs, ys, strict=True):
        parent, depth = _fifo_bfs(known if on_current else m0, int(x))
        if depth[y] > 0:
            node = int(y)
            while node != x:
                known[x, node] = True
                node = int(parent[node])
        out.append(known.sum())
    V = m0.shape[0]
    curve: np.ndarray = np.asarray(out, dtype=np.float64) / (V * (V - 1))
    return curve


def test_sample_graph_is_directed_bernoulli() -> None:
    m0 = sample_graph(300, 0.05, np.random.default_rng(0))
    assert m0.dtype == np.bool_ and m0.shape == (300, 300)
    assert not m0.diagonal().any()
    assert not np.array_equal(m0, m0.T)
    n = 300 * 299
    assert abs(m0.sum() / n - 0.05) < 4 * math.sqrt(0.05 * 0.95 / n)


def test_bfs_forest_matches_fifo_bfs_and_shortest_paths() -> None:
    m0 = sample_graph(40, 0.08, np.random.default_rng(1))
    forest = bfs_forest(m0)
    for root in range(40):
        parent, depth = _fifo_bfs(m0, root)
        np.testing.assert_array_equal(forest.parent[root], parent)
        np.testing.assert_array_equal(forest.depth[root], depth)
    dist = shortest_path(m0.astype(float), directed=True, unweighted=True)
    np.testing.assert_array_equal(np.where(np.isinf(dist), -1, dist).astype(int), forest.depth)
    np.testing.assert_array_equal(forest.source, m0)
    x, y = map(int, np.argwhere(forest.depth == forest.depth.max())[0])
    path = forest.path(x, y)
    assert path is not None and path[0] == x and path[-1] == y
    assert len(path) == forest.depth[x, y] + 1
    assert all(m0[u, v] for u, v in itertools.pairwise(path))


def test_subtree_sizes_count_paths_through_each_vertex() -> None:
    m0 = sample_graph(30, 0.1, np.random.default_rng(2))
    forest = bfs_forest(m0)
    brute = np.zeros((30, 30), dtype=np.int64)
    for a in range(30):
        for b in range(30):
            path = forest.path(a, b)
            for z in path[1:] if path else []:
                brute[a, z] += 1  # (a, z) is added whenever (a, b) is sampled: Eq. (A.1)
    np.testing.assert_array_equal(forest.subtree_sizes, brute)


@pytest.mark.parametrize("on_current", [False, True])
def test_vectorised_simulation_equals_literal_procedure(on_current: bool) -> None:
    rng = np.random.default_rng(3)
    m0 = sample_graph(25, 0.12, rng)
    xs, ys = sample_pairs(25, 1500, rng)
    assert np.all(xs != ys)
    expected = _literal_simulation(m0, xs, ys, on_current=on_current)
    got = accuracy_curve_current_graph(m0, xs, ys) if on_current else accuracy_curve(bfs_forest(m0), xs, ys)
    np.testing.assert_array_equal(got, expected)


# ----------------------------------------------------------------------------- toy model: accuracy


def test_simulation_is_deterministic_monotone_and_bounded() -> None:
    a = simulate(60, 0.05, 8000, n_graph_seeds=2, n_sample_seeds=3, seed=11)
    b = simulate(60, 0.05, 8000, n_graph_seeds=2, n_sample_seeds=3, seed=11)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.std, b.std)
    assert a.exact is not None and b.exact is not None
    np.testing.assert_array_equal(a.exact, b.exact)
    c = simulate(60, 0.05, 8000, n_graph_seeds=2, n_sample_seeds=3, seed=12)
    assert not np.array_equal(a.mean, c.mean)
    for curve in (a.mean, *a.per_graph_mean, *a.exact):
        assert np.all(np.diff(curve) >= -1e-12)
        assert curve[0] >= 0.0 and curve[-1] <= 1.0
    # Acc(M_0) = |D_source|/(V(V−1)), a Binomial(V(V−1), p) proportion: near p.
    n = 60 * 59
    assert np.all(np.abs(a.per_graph_mean[:, 0] - 0.05) < 4 * math.sqrt(0.05 * 0.95 / n))
    np.testing.assert_allclose(a.per_graph_mean[:, 0], a.source_density, rtol=1e-12)
    # Graph g does not depend on the number of generation seeds.
    d = simulate(60, 0.05, 10, n_graph_seeds=2, n_sample_seeds=1, seed=11)
    np.testing.assert_array_equal(d.plateau, a.plateau)


def test_monte_carlo_matches_closed_form() -> None:
    res = simulate(100, 0.03, 30_000, n_sample_seeds=24, seed=5)
    assert res.exact is not None
    se = res.std / math.sqrt(res.n_sample_seeds)
    assert np.all(np.abs(res.mean - res.exact[0]) <= 6 * se + 1e-12)
    assert res.exact[0][0] == res.source_density[0]


def test_empirical_mixture_is_eq_2_2() -> None:
    forest = bfs_forest(sample_graph(80, 3 / 80, np.random.default_rng(6)))
    mix = empirical_mixture(forest)
    assert mix.mu.sum() == pytest.approx(1.0)
    assert np.all(mix.k >= 1) and np.all(mix.k <= 79)
    assert mix.plateau == pytest.approx(forest.reachable.sum() / (80 * 79))
    t = np.array([0, 10, 1000, 10**7])
    acc = exact_accuracy(forest, t)
    assert acc[0] == pytest.approx(mix.p) and acc[-1] == pytest.approx(mix.plateau)
    np.testing.assert_allclose(acc, mixture_of_exponentials(t, mix.p, mix.C, mix.mu, mix.a))


def test_fig_a3_setting_three_regimes_and_plateau() -> None:
    fig = figure_a3()
    res = fig.result
    assert (res.V, res.p, res.steps, res.n_graph_seeds) == (100, 0.03, FIG_A3_STEPS, 1)
    assert res.t[0] == 0 and res.t[-1] == 100_000
    assert np.all(np.diff(res.mean) >= 0)
    assert abs(res.mean[0] - FIG_A3_P) < 4 * math.sqrt(0.03 * 0.97 / 9900)
    for name, (lo, hi) in FIG_A3_REGIMES.items():
        t, acc = fig.panel(name)
        assert t[0] == lo and t[-1] == hi and acc.size == hi - lo + 1
    # By t = 10⁵ ≈ 10·V(V−1) every pair has had ≥ 10 expected chances: Acc has reached |R|/(V(V−1)).
    assert res.mean[-1] == pytest.approx(res.plateau[0], abs=1e-3)
    assert res.mean[-1] <= 1.0
    # Theorem 1 as t → ∞ puts the plateau within a factor (1 ± ε) of p + C_λ. ε = 0.1 because at V = 100 the
    # giant in/out sets fluctuate by Θ(√V) vertices (Lemma A.5.1), ~5% here (sd of |R|/(V(V−1)) over M0 draws
    # ≈ 0.043), and p + C_λ double counts D_source ⊂ R by up to p = 0.03.
    target = FIG_A3_P + C_lambda(3.0)
    assert (1 - 0.1) * target <= res.mean[-1] <= (1 + 0.1) * target
    # Three regimes: fast early growth, slower middle growth, flat tail.
    slope = [np.polyfit(*fig.panel(name), 1)[0] for name in ("linear", "log_linear", "plateau")]
    assert slope[0] > slope[1] > slope[2] >= 0
    assert np.ptp(fig.panel("plateau")[1]) < 0.02


def test_theorem_1_envelopes_and_plateau_averaged_over_graphs_at_v_100() -> None:
    # Finite-V sanity check only: the theorem is asymptotic in V.
    t = np.unique(np.geomspace(1, 100_000, 60).astype(np.int64))
    res = simulate(FIG_A3_V, FIG_A3_P, 100_000, n_graph_seeds=20, n_sample_seeds=1, seed=0, t_eval=t)
    assert res.exact is not None
    avg = res.exact.mean(axis=0)
    lower, upper = bounds(t, FIG_A3_V, FIG_A3_P, 0.1)
    assert np.all(lower <= avg) and np.all(avg <= upper)
    # The Poisson branching-process approximation of Ap. A.5 tracks the same curve. Tolerance 0.06: it tends
    # to p + C_λ, which exceeds E|R|/(V(V−1)) ≈ C_λ by p = 0.03, plus the sampling error of 20 graphs (~0.01).
    approx = branching_process_accuracy(t, FIG_A3_V, 3.0)
    assert np.max(np.abs(approx - avg)) < 0.06
    assert approx[-1] == pytest.approx(FIG_A3_P + C_lambda(3.0), abs=1e-3)
    # Plateau |R|/(V(V−1)) over the 20 graphs: it tends to C_λ, and at V = 100 its mean is within 4 standard
    # errors of C_λ and inside Theorem 1's (1 ± ε) band around p + C_λ with ε = 0.1 (see the Fig. A.3 test).
    mean, sd = res.plateau.mean(), res.plateau.std(ddof=1)
    assert abs(mean - C_lambda(3.0)) <= 4 * sd / math.sqrt(res.n_graph_seeds)
    assert (1 - 0.1) * (FIG_A3_P + C_lambda(3.0)) <= mean <= FIG_A3_P + C_lambda(3.0)


def test_published_fig_a3_matches_bfs_on_current_graph_not_on_m0() -> None:
    # Documents a thesis discrepancy: L1763 runs the BFS on M0, but the published Fig. A.3 (FIG_A3_DIGITISED,
    # read from the vector figure) is reproduced only when the BFS runs on M_{t−1}. Shapes are compared after
    # dividing by the plateau, which depends on the M0 draw (published 0.903, ours 0.856 for seed 0).
    t = np.array(sorted(FIG_A3_DIGITISED))
    published = np.array([FIG_A3_DIGITISED[k] for k in t]) / FIG_A3_DIGITISED[100_000]
    errors = {}
    for bfs_graph in ("M0", "current"):
        res = simulate(100, 0.03, 100_000, n_sample_seeds=1, seed=0, t_eval=t, bfs_graph=bfs_graph)
        errors[bfs_graph] = np.max(np.abs(res.mean / res.plateau[0] - published))
        if bfs_graph == "current":
            assert res.exact is None
    assert errors["current"] < 0.03
    assert errors["M0"] > 0.1


def test_simulate_validation() -> None:
    with pytest.raises(ValueError):
        simulate(10, 0.3, 5, n_sample_seeds=0)
    with pytest.raises(ValueError):
        simulate(10, 0.3, 5, t_eval=[6])
    with pytest.raises(ValueError):
        simulate(10, 0.3, 5, bfs_graph="M1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        accuracy_curve(bfs_forest(np.zeros((4, 4), bool)), [1], [1])


# ----------------------------------------------------------------------------- mixture-of-exponentials fit

# Thesis x range: Fig. 2.6 spans ~10⁻¹ M to 455M synthetic tokens (§2.7.3, L1832–1833).
X_GRID = np.geomspace(0.1, THESIS_MAX_TOKENS_M, 40)

# EntiGraph CPT points (tokens in M, accuracy in %) digitised from the vector drawing of Fig. 2.2 / 2.6
# (docs/verification/entigraph.md, Appendix X; approximate, ±1–2% in x and ±0.05 pp in y).
FIG_2_6_DIGITISED = np.array(
    [
        (0.182, 40.15), (0.319, 41.15), (0.455, 41.21), (0.592, 41.73), (0.728, 42.60), (0.864, 43.02),
        (0.91, 42.96), (1.14, 43.39), (1.82, 43.48), (2.73, 44.14), (3.64, 45.22), (4.55, 45.65),
        (5.46, 45.70), (6.37, 47.25), (8.19, 47.18), (9.1, 47.57), (13.6, 49.46), (22.8, 50.33),
        (25.0, 50.33), (29.6, 50.74), (38.7, 50.88), (45.5, 51.23), (68.2, 52.18), (114, 52.52),
        (159, 52.76), (191, 53.13), (205, 53.43), (237, 53.84), (250, 54.26), (296, 54.56),
        (328, 54.90), (341, 54.85), (373, 55.03), (414, 56.00), (441, 55.83), (450, 56.22),
    ]
)  # fmt: skip


def test_thesis_fit_constant() -> None:
    # Ap. A.5.1, L4507: y(x) = 64.5456 − 13.8352·0.9989^x − 8.4705·0.8961^x − 3.932·0.0546^x.
    assert THESIS_FIT.a == 64.5456
    assert THESIS_FIT.b == (13.8352, 8.4705, 3.932)
    assert THESIS_FIT.r == (0.9989, 0.8961, 0.0546)
    # Consistent with the reported accuracy at 455M tokens, 56.22% (§2.4, L1409).
    assert THESIS_FIT.predict(455.0) == pytest.approx(56.22, abs=0.1)
    assert np.all(np.diff(THESIS_FIT.predict(X_GRID)) > 0)


def test_fit_recovers_thesis_parameters_from_noiseless_points() -> None:
    fit = fit_mixture_exp(X_GRID, THESIS_FIT.predict(X_GRID))
    np.testing.assert_allclose(fit.params.to_vector(), THESIS_FIT.to_vector(), rtol=1e-6)
    assert fit.rmse < 1e-8
    assert fit.n_points == X_GRID.size
    assert list(fit.params.r) == sorted(fit.params.r, reverse=True)
    again = fit_mixture_exp(X_GRID, THESIS_FIT.predict(X_GRID))
    np.testing.assert_array_equal(again.params.to_vector(), fit.params.to_vector())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fit_is_robust_to_small_noise(seed: int) -> None:
    sigma = 0.05  # pp; the thesis fit leaves an RMS residual of ~0.26 pp on the real points
    clean = THESIS_FIT.predict(X_GRID)
    noisy = clean + np.random.default_rng(seed).normal(0.0, sigma, X_GRID.size)
    fit = fit_mixture_exp(X_GRID, noisy)
    assert fit.rmse < 2 * sigma
    assert np.max(np.abs(fit.predict(X_GRID) - clean)) < 3 * sigma
    # Rates are well identified; a and b1 individually are not (r1^455 ≈ 0.6: the asymptote is extrapolated),
    # so only their effect on predictions is checked above.
    assert abs(fit.params.r[0] - 0.9989) < 1e-3
    assert abs(fit.params.r[1] - 0.8961) < 0.01
    assert abs(fit.params.r[2] - 0.0546) < 0.03
    assert fit.stderr is not None and np.all(np.isfinite(fit.stderr))
    assert fit.covariance is not None and fit.covariance.shape == (7, 7)


def test_fit_on_digitised_fig_2_6_reproduces_the_thesis_fit() -> None:
    x, y = FIG_2_6_DIGITISED[:, 0], FIG_2_6_DIGITISED[:, 1]
    fit = fit_mixture_exp(x, y)
    thesis_rmse = math.sqrt(float(np.mean((THESIS_FIT.predict(x) - y) ** 2)))
    # A least-squares optimum cannot be worse than the thesis' parameters on the same points.
    assert fit.rmse <= thesis_rmse + 1e-9
    assert fit.rmse < 0.3
    np.testing.assert_allclose(fit.params.r, THESIS_FIT.r, atol=1e-3)
    assert abs(fit.params.a - THESIS_FIT.a) < 0.5
    np.testing.assert_allclose(fit.params.b, THESIS_FIT.b, atol=0.5)


def test_fit_validation() -> None:
    with pytest.raises(ValueError):
        fit_mixture_exp([1, 2, 3], [1, 2, 3])  # 7 parameters need at least 7 points
    with pytest.raises(ValueError):
        fit_mixture_exp(-X_GRID, THESIS_FIT.predict(X_GRID))
    one = fit_mixture_exp(X_GRID, 50 - 5 * 0.9**X_GRID, n_terms=1)
    assert one.params.a == pytest.approx(50) and one.params.b[0] == pytest.approx(5)
    assert one.params.r[0] == pytest.approx(0.9)
