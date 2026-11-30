"""Toy model of EntiGraph scaling: memorisation on a random directed graph (thesis §2.7.1, Ap. A.5).

The model, as stated in §2.7.1 (memoria.txt L1735–1775):

* ``V`` entities. Each ordered pair ``(x, y)``, ``x ≠ y``, is in ``D_source`` independently with probability
  ``p = λ/V`` (L1741–1745). ``M0 ∈ {0,1}^{V×V}`` is its adjacency matrix: i.i.d. Bernoulli(p) off-diagonal
  entries and a zero diagonal (L1752–1754). ``M0`` is *not* symmetric: the BFS runs "on the directed graph
  represented by the adjacency matrix M0" (L1763).
* Step ``t = 1, 2, …``: sample ``(x_t, y_t)`` uniformly among ordered pairs with ``x ≠ y`` (L1760); run a BFS
  on ``M0`` (always ``M0``, never ``M_{t−1}``) from ``x_t``. If ``y_t`` is unreachable do nothing; otherwise
  take the path ``(x_t, z^1, …, z^k, y_t)`` and set
  ``D_t = {(x_t, z^1), …, (x_t, z^k), (x_t, y_t)} ∪ D_{t−1}`` with ``D_0 = D_source`` (L1763–1766). The path
  is the shortest path given by the BFS tree rooted at ``x_t`` (Ap. A.5, L4202 and L4342–4345).
* ``M_t = M_{t−1} + Σ_{(x,y) ∈ D_t \\ D_{t−1}} I_xy`` (L1766–1767), i.e. ``M_t`` is the indicator of ``D_t``
  and starts from ``M0``.
* ``Acc(M_t) = E[‖M_t‖₁ | M0] / (V(V−1))`` (L1771), the expectation being over the synthetic-generation
  randomness only, not over ``D_source``.

Fig. A.3 discrepancy (reported for DECISIONS): the curve published in Fig. A.3 is *not* reproduced by the
procedure as written. Digitising its vector drawing gives Acc ≈ 0.152 / 0.659 / 0.880 / 0.903 at
t = 10³ / 1.2·10⁴ / 3.5·10⁴ / 10⁵ (:data:`FIG_A3_DIGITISED`), whereas BFS on ``M0`` gives ≈ 0.20–0.24 at t =
10³ for every ``M0`` we drew. Running the BFS on the current knowledge graph ``M_{t−1}`` instead reproduces
the published shape (after dividing by the plateau: RMS ≈ 0.004, max ≤ 0.015 on the M0 draws tried). The text
(L1763) and the proof of Theorem 1, which needs ``q_ij`` independent of ``t`` (Ap. A.5, L4166–4170), both use
``M0``, so ``M0`` is the default here; ``bfs_graph="current"`` is offered to reproduce the published figure.

Implementation notes:

* BFS tie-break (not specified in the thesis): FIFO queue with out-neighbours scanned in increasing index,
  so the parent of a vertex is the first vertex that discovers it.
* Since the BFS always runs on ``M0``, one BFS tree per source is computed once per ``M0``
  (:func:`bfs_forest`).
* ``(i, j)`` enters ``D_t`` at the first step that samples ``(i, b)`` with ``b`` in the subtree of ``j`` in
  the BFS tree rooted at ``i``; :func:`entry_times` takes a bottom-up minimum over the tree levels. This is
  exactly the step-by-step procedure for the same pair sequence (the tests check it against a literal
  implementation).
* That subtree size ``k`` gives ``q_ij = k/(V(V−1))`` (Eq. A.1, L4336–4345), so the conditional expectation is
  available in closed form: ``Acc(M_t) = |D_source|/N + Σ_{(i,j) ∈ R \\ D_source} (1 − (1 − q_ij)^t)/N`` with
  ``N = V(V−1)`` (proof of Theorem 1, L4160–4180). This is Eq. (2.2) with an explicit µ
  (:func:`empirical_mixture`, :func:`exact_accuracy`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from csia.entigraph.theory.bounds import mixture_of_exponentials

BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
BFSGraph = Literal["M0", "current"]

__all__ = [
    "FIG_A3_DIGITISED",
    "FIG_A3_P",
    "FIG_A3_REGIMES",
    "FIG_A3_STEPS",
    "FIG_A3_V",
    "BFSForest",
    "FigureA3",
    "MixtureComponents",
    "SimulationResult",
    "accuracy_curve",
    "accuracy_curve_current_graph",
    "bfs_forest",
    "empirical_mixture",
    "entry_times",
    "exact_accuracy",
    "figure_a3",
    "sample_graph",
    "sample_pairs",
    "simulate",
]

# Fig. A.3 (Ap. A.5.1, L4461–4462, thesis p.88): "for V = 100 and p = 0.03" (so λ = pV = 3).
FIG_A3_V = 100
FIG_A3_P = 0.03
# Panel x-ranges measured on the vector drawing of Fig. A.3 (axis ticks vs curve end points):
# (a) t ∈ [0, 12 000], (b) t ∈ [12 000, 35 000] on a log axis, (c) t ∈ [35 000, 100 000]. The three panels
# join continuously (Acc ≈ 0.66 at t = 12 000 and ≈ 0.88 at t = 35 000), so they are one run of 10⁵ steps.
FIG_A3_REGIMES: dict[str, tuple[int, int]] = {
    "linear": (0, 12_000),
    "log_linear": (12_000, 35_000),
    "plateau": (35_000, 100_000),
}
FIG_A3_STEPS = 100_000
# Points of the published Fig. A.3 curve (thesis p.88), t -> Acc, read from its vector drawing with the axes
# calibrated on the grid lines (reading error about ±0.003). Approximate reference values, not thesis text.
FIG_A3_DIGITISED: dict[int, float] = {
    100: 0.050,
    500: 0.105,
    1_000: 0.152,
    2_000: 0.224,
    4_000: 0.347,
    8_000: 0.530,
    12_000: 0.659,
    20_000: 0.799,
    35_000: 0.880,
    50_000: 0.898,
    100_000: 0.903,
}
# Not stated in the thesis (docs/verification/entigraph.md, note 19): number of generation seeds averaged.
_FIG_A3_SAMPLE_SEEDS = 16


# --------------------------------------------------------------------------- graph and BFS trees


def sample_graph(V: int, p: float, rng: np.random.Generator) -> BoolArray:
    """``M0``: directed adjacency matrix with i.i.d. Bernoulli(p) off-diagonal entries (§2.7.1,
    L1752–1754)."""
    if V < 2:
        raise ValueError(f"need at least two entities, got V={V}")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    m0 = rng.random((V, V)) < p
    np.fill_diagonal(m0, False)
    return m0


@dataclass(frozen=True, eq=False)
class BFSForest:
    """The BFS trees of ``M0``, one per root (row ``i`` is the tree rooted at ``i``).

    ``parent[i, j]`` is the predecessor of ``j`` on the BFS path from ``i`` (``-1`` if ``j == i`` or ``j`` is
    not reachable); ``depth[i, j]`` is the shortest-path length (0 on the diagonal, ``-1`` if unreachable).
    """

    parent: IntArray
    depth: IntArray

    @property
    def num_vertices(self) -> int:
        return int(self.parent.shape[0])

    @property
    def reachable(self) -> BoolArray:
        """``R``: ordered pairs ``i ≠ j`` with ``j`` reachable from ``i`` in ``M0`` (Ap. A.5, L4185–4187)."""
        return np.asarray(self.depth > 0)

    @property
    def source(self) -> BoolArray:
        """``D_source`` (= ``M0``): pairs at distance 1."""
        return np.asarray(self.depth == 1)

    def path(self, x: int, y: int) -> list[int] | None:
        """The BFS path ``[x, z^1, …, z^k, y]`` used at a step that samples ``(x, y)``; ``None`` if
        unreachable."""
        if x == y or self.depth[x, y] < 0:
            return None
        nodes = [y]
        while nodes[-1] != x:
            nodes.append(int(self.parent[x, nodes[-1]]))
        return nodes[::-1]

    @functools.cached_property
    def levels(self) -> tuple[tuple[IntArray, IntArray, IntArray], ...]:
        """For depth ``d = 1..max``: ``(roots, vertices, parents)`` of all tree nodes at depth ``d``."""
        out = []
        max_depth = int(self.depth.max(initial=0))
        for d in range(1, max_depth + 1):
            rows, cols = np.nonzero(self.depth == d)
            out.append((rows.astype(np.int64), cols.astype(np.int64), self.parent[rows, cols]))
        return tuple(out)

    @functools.cached_property
    def subtree_sizes(self) -> IntArray:
        """``k[i, j]``: number of descendants of ``j`` in the tree rooted at ``i``, ``j`` included.

        Ap. A.5 (L4342–4345): the numerator of Eq. (A.1) is this count.

        ``q_ij = k[i, j] / (V(V−1))`` is the probability that one step adds ``(i, j)``. Zero for unreachable
        pairs and on the diagonal.
        """
        sizes = np.where(self.reachable, 1, 0).astype(np.int64)
        for rows, cols, parents in reversed(self.levels[1:]):  # depth ≥ 2: push sizes to the parent
            np.add.at(sizes, (rows, parents), sizes[rows, cols])
        return sizes


def bfs_forest(m0: ArrayLike) -> BFSForest:
    """BFS from every vertex of the directed graph ``M0`` (§2.7.1, L1762–1763).

    Level-synchronous and vectorised, but equivalent to a FIFO-queue BFS that scans out-neighbours in
    increasing index order: within a level, new vertices are ordered by (discovering parent's queue position,
    index).
    """
    adj = np.asarray(m0, dtype=bool)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"M0 must be a square matrix, got shape {adj.shape}")
    V = adj.shape[0]
    adj = adj.copy()
    np.fill_diagonal(adj, False)
    parent = np.full((V, V), -1, dtype=np.int64)
    depth = np.full((V, V), -1, dtype=np.int64)
    for root in range(V):
        visited = np.zeros(V, dtype=bool)
        visited[root] = True
        depth[root, root] = 0
        frontier = np.array([root], dtype=np.int64)  # in FIFO (discovery) order
        d = 0
        while frontier.size:
            cand = adj[frontier] & ~visited  # (|frontier|, V)
            new = np.flatnonzero(cand.any(axis=0))
            if new.size == 0:
                break
            first = cand[:, new].argmax(axis=0)  # first frontier vertex (in queue order) with an edge
            parent[root, new] = frontier[first]
            d += 1
            depth[root, new] = d
            visited[new] = True
            frontier = new[np.lexsort((new, first))]
    return BFSForest(parent=parent, depth=depth)


# --------------------------------------------------------------------------- one trajectory


def sample_pairs(V: int, steps: int, rng: np.random.Generator) -> tuple[IntArray, IntArray]:
    """``(x_t, y_t)`` for ``t = 1..steps``, uniform over ordered pairs with ``x ≠ y`` (§2.7.1, L1760)."""
    if V < 2:
        raise ValueError(f"need at least two entities, got V={V}")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    xs = rng.integers(0, V, size=steps, dtype=np.int64)
    ys = rng.integers(0, V - 1, size=steps, dtype=np.int64)
    ys += ys >= xs  # uniform over the V − 1 targets different from x
    return xs, ys


def entry_times(forest: BFSForest, xs: ArrayLike, ys: ArrayLike) -> IntArray:
    """Step at which each pair enters ``D_t`` along the trajectory ``(xs[t−1], ys[t−1])``, ``t = 1..steps``.

    ``0`` for ``D_source`` (``D_0 = D_source``, L1765), ``t ≥ 1`` for pairs added by the procedure, and
    ``steps + 1`` for pairs not in ``D_steps`` (never-reachable pairs and the diagonal included).
    """
    x = np.asarray(xs, dtype=np.int64)
    y = np.asarray(ys, dtype=np.int64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("xs and ys must be 1-D arrays of the same length")
    V = forest.num_vertices
    steps = int(x.shape[0])
    if steps and (np.any(x == y) or x.min() < 0 or y.min() < 0 or max(x.max(), y.max()) >= V):
        raise ValueError("pairs must satisfy 0 <= x, y < V and x != y")
    never = steps + 1
    first_hit = np.full(V * V, never, dtype=np.int64)
    uniq, idx = np.unique(x * V + y, return_index=True)
    first_hit[uniq] = idx + 1  # steps are numbered from 1
    # A sampled unreachable target adds nothing ("do nothing", L1764).
    times = np.where(forest.reachable, first_hit.reshape(V, V), never)
    # (i, j) is added at the first step that samples (i, b) with b in the subtree of j: bottom-up minimum.
    for rows, cols, parents in reversed(forest.levels[1:]):
        np.minimum.at(times, (rows, parents), times[rows, cols])
    times[forest.source] = 0
    return times


def accuracy_curve(forest: BFSForest, xs: ArrayLike, ys: ArrayLike) -> FloatArray:
    """``‖M_t‖₁ / (V(V−1))`` for ``t = 0..steps`` along one trajectory (one draw of the generation
    randomness)."""
    times = entry_times(forest, xs, ys)
    steps = int(np.asarray(xs).shape[0])
    V = forest.num_vertices
    counts = np.bincount(times[times <= steps], minlength=steps + 1)
    return np.cumsum(counts) / float(V * (V - 1))


def accuracy_curve_current_graph(m0: ArrayLike, xs: ArrayLike, ys: ArrayLike) -> FloatArray:
    """Like :func:`accuracy_curve`, but each BFS runs on the current graph ``M_{t−1}`` instead of ``M0``.

    Not the procedure of §2.7.1 (L1763 says ``M0``); this variant reproduces the published Fig. A.3 (see the
    module docstring). Same tie-break as :func:`bfs_forest`. Reachability in ``M_{t−1}`` equals reachability
    in ``M0`` (every added pair is in the transitive closure of ``M0``), and a pair already in ``M_{t−1}``
    yields the one-edge path that adds nothing, so a BFS is only needed when a step adds at least
    ``(x_t, y_t)``: at most ``|R \\ D_source|`` BFS calls per trajectory.
    """
    known = np.array(m0, dtype=bool)
    if known.ndim != 2 or known.shape[0] != known.shape[1]:
        raise ValueError(f"M0 must be a square matrix, got shape {known.shape}")
    np.fill_diagonal(known, False)
    x_arr = np.asarray(xs, dtype=np.int64)
    y_arr = np.asarray(ys, dtype=np.int64)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("xs and ys must be 1-D arrays of the same length")
    V = known.shape[0]
    if x_arr.size and (
        np.any(x_arr == y_arr) or min(x_arr.min(), y_arr.min()) < 0 or max(x_arr.max(), y_arr.max()) >= V
    ):
        raise ValueError("pairs must satisfy 0 <= x, y < V and x != y")
    reachable = bfs_forest(known).reachable
    counts = np.zeros(x_arr.size + 1, dtype=np.int64)
    counts[0] = int(known.sum())
    parent = np.empty(V, dtype=np.int64)
    for step, (x, y) in enumerate(zip(x_arr.tolist(), y_arr.tolist(), strict=True), start=1):
        if known[x, y] or not reachable[x, y]:
            continue
        visited = np.zeros(V, dtype=bool)
        visited[x] = True
        frontier = np.array([x], dtype=np.int64)
        while not visited[y]:
            cand = known[frontier] & ~visited
            new = np.flatnonzero(cand.any(axis=0))
            first = cand[:, new].argmax(axis=0)
            parent[new] = frontier[first]
            visited[new] = True
            frontier = new[np.lexsort((new, first))]
        node = y
        while node != x:
            if not known[x, node]:
                known[x, node] = True
                counts[step] += 1
            node = int(parent[node])
    return np.cumsum(counts) / float(V * (V - 1))


# --------------------------------------------------------------------------- closed form (Eq. 2.2 / A.1)


@dataclass(frozen=True, eq=False)
class MixtureComponents:
    """Eq. (2.2) parameters of a fixed ``M0``: ``Acc(M_t) = p + C(1 − Σ_k µ(k)(1 − a_k)^t)`` exactly.

    ``p = |D_source|/N`` and ``C = |R \\ D_source|/N`` (``N = V(V−1)``); ``k`` are the distinct subtree sizes
    over ``R \\ D_source``, ``mu`` their frequencies and ``a = k/N`` (Ap. A.5, L4364–4372). Unlike the thesis'
    ``C`` ("proportion of vertex pairs (i, j) such that i ∼ j", L4364), this ``C`` excludes ``D_source``,
    which is already counted in ``p``; with that convention the identity is exact rather than asymptotic.
    """

    p: float
    C: float
    k: IntArray
    mu: FloatArray
    a: FloatArray

    @property
    def plateau(self) -> float:
        """``lim_{t→∞} Acc(M_t) = |R|/N``: the density of reachable pairs (Ap. A.5.1, L4419–4421)."""
        return self.p + self.C

    def accuracy(self, t: ArrayLike) -> FloatArray:
        return mixture_of_exponentials(t, self.p, self.C, self.mu, self.a)


def empirical_mixture(forest: BFSForest) -> MixtureComponents:
    """Exact Eq. (2.2) parameters for the ``M0`` behind ``forest`` (``q_ij`` from Eq. A.1, L4336–4345)."""
    V = forest.num_vertices
    n_pairs = V * (V - 1)
    added = forest.reachable & ~forest.source  # R \ D_source
    sizes = forest.subtree_sizes[added]
    k, counts = np.unique(sizes, return_counts=True)
    n_added = int(added.sum())
    mu = counts / n_added if n_added else counts.astype(np.float64)
    return MixtureComponents(
        p=float(forest.source.sum()) / n_pairs,
        C=n_added / n_pairs,
        k=k.astype(np.int64),
        mu=mu.astype(np.float64),
        a=k / float(n_pairs),
    )


def exact_accuracy(forest: BFSForest, t: ArrayLike) -> FloatArray:
    """``Acc(M_t) = E[‖M_t‖₁ | M0]/(V(V−1))`` in closed form (proof of Theorem 1, L4160–4180, with Eq.
    A.1)."""
    return empirical_mixture(forest).accuracy(t)


# --------------------------------------------------------------------------- Monte Carlo


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """Toy-model accuracy curves.

    ``mean``/``std`` are over all ``n_graph_seeds × n_sample_seeds`` trajectories (``std`` with ``ddof=1``,
    zero for a single run). ``per_graph_mean[g]`` is the Monte Carlo estimate of ``Acc(M_t)`` for graph ``g``
    (the thesis' definition conditions on ``M0``); ``exact[g]`` is its closed form (``None`` if not requested
    or if ``bfs_graph == "current"``, where no closed form is available). ``source_density[g] = Acc(M_0)`` and
    ``plateau[g] = |R|/(V(V−1)) = lim_{t→∞} Acc(M_t)`` (both variants share the limit).
    """

    V: int
    p: float
    steps: int
    seed: int
    n_graph_seeds: int
    n_sample_seeds: int
    bfs_graph: BFSGraph
    t: IntArray
    mean: FloatArray
    std: FloatArray
    per_graph_mean: FloatArray
    exact: FloatArray | None
    source_density: FloatArray
    plateau: FloatArray

    @property
    def lam(self) -> float:
        return self.p * self.V


def _graph_rng(seed: int, graph: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0, graph)))


def _sample_rng(seed: int, graph: int, sample: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, graph, sample)))


def simulate(
    V: int,
    p: float,
    steps: int,
    *,
    n_graph_seeds: int = 1,
    n_sample_seeds: int = _FIG_A3_SAMPLE_SEEDS,
    seed: int = 0,
    t_eval: ArrayLike | None = None,
    exact: bool = True,
    bfs_graph: BFSGraph = "M0",
) -> SimulationResult:
    """Simulate the toy model of §2.7.1 and average ``‖M_t‖₁/(V(V−1))`` over generation seeds.

    Graph ``g`` is drawn from ``SeedSequence(seed, spawn_key=(0, g))`` and its trajectories from
    ``SeedSequence(seed, spawn_key=(1, g, s))``, so results are deterministic given ``seed`` and graph ``g``
    does not depend on ``n_sample_seeds``. ``t_eval`` (integers in ``[0, steps]``) defaults to ``0..steps``.
    ``bfs_graph="M0"`` is the procedure of §2.7.1; ``"current"`` runs each BFS on ``M_{t−1}`` (the variant
    that reproduces the published Fig. A.3, see the module docstring).
    """
    if bfs_graph not in ("M0", "current"):
        raise ValueError(f"bfs_graph must be 'M0' or 'current', got {bfs_graph!r}")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if n_graph_seeds < 1 or n_sample_seeds < 1:
        raise ValueError("n_graph_seeds and n_sample_seeds must be >= 1")
    t = np.arange(steps + 1, dtype=np.int64) if t_eval is None else np.asarray(t_eval, dtype=np.int64)
    if t.ndim != 1 or (t.size and (t.min() < 0 or t.max() > steps)):
        raise ValueError(f"t_eval must be a 1-D array of integers in [0, {steps}]")
    n_pairs = float(V * (V - 1))
    total = np.zeros(t.shape, dtype=np.float64)
    total_sq = np.zeros(t.shape, dtype=np.float64)
    per_graph = np.zeros((n_graph_seeds, t.size), dtype=np.float64)
    use_exact = exact and bfs_graph == "M0"
    exact_curves = np.zeros((n_graph_seeds, t.size), dtype=np.float64) if use_exact else None
    source_density = np.zeros(n_graph_seeds, dtype=np.float64)
    plateau = np.zeros(n_graph_seeds, dtype=np.float64)
    for g in range(n_graph_seeds):
        m0 = sample_graph(V, p, _graph_rng(seed, g))
        forest = bfs_forest(m0)
        source_density[g] = forest.source.sum() / n_pairs
        plateau[g] = forest.reachable.sum() / n_pairs
        if exact_curves is not None:
            exact_curves[g] = exact_accuracy(forest, t)
        for s in range(n_sample_seeds):
            xs, ys = sample_pairs(V, steps, _sample_rng(seed, g, s))
            if bfs_graph == "M0":
                curve = accuracy_curve(forest, xs, ys)[t]
            else:
                curve = accuracy_curve_current_graph(m0, xs, ys)[t]
            per_graph[g] += curve
            total += curve
            total_sq += curve * curve
        per_graph[g] /= n_sample_seeds
    n_runs = n_graph_seeds * n_sample_seeds
    mean = total / n_runs
    if n_runs > 1:
        var = np.maximum(total_sq - n_runs * mean * mean, 0.0) / (n_runs - 1)
        std = np.sqrt(var)
    else:
        std = np.zeros_like(mean)
    return SimulationResult(
        V=V,
        p=p,
        steps=steps,
        seed=seed,
        n_graph_seeds=n_graph_seeds,
        n_sample_seeds=n_sample_seeds,
        bfs_graph=bfs_graph,
        t=t,
        mean=mean,
        std=std,
        per_graph_mean=per_graph,
        exact=exact_curves,
        source_density=source_density,
        plateau=plateau,
    )


# --------------------------------------------------------------------------- Fig. A.3


@dataclass(frozen=True, eq=False)
class FigureA3:
    """Simulation in the setting of Fig. A.3 and its three panels (Ap. A.5.1, L4455–4462, L4487–4488)."""

    result: SimulationResult
    regimes: dict[str, tuple[int, int]]

    def panel(self, name: str) -> tuple[IntArray, FloatArray]:
        """``(t, mean accuracy)`` restricted to the panel's ``t`` range
        (``linear``/``log_linear``/``plateau``)."""
        lo, hi = self.regimes[name]
        mask = (self.result.t >= lo) & (self.result.t <= hi)
        return self.result.t[mask], self.result.mean[mask]


def figure_a3(
    *,
    steps: int = FIG_A3_STEPS,
    n_graph_seeds: int = 1,
    n_sample_seeds: int = _FIG_A3_SAMPLE_SEEDS,
    seed: int = 0,
    exact: bool = True,
    bfs_graph: BFSGraph = "M0",
) -> FigureA3:
    """Reproduce the setting of Fig. A.3: ``V = 100``, ``p = 0.03``, ``t ∈ [0, 10⁵]``.

    One ``M0`` by default because ``Acc`` is defined conditionally on ``M0`` (L1771) and the figure shows a
    single curve. The number of generation seeds is not given in the thesis; 16 is an implementation choice
    (the Monte Carlo standard error is then below 0.002, and ``result.exact`` has none). Pass
    ``bfs_graph="current"`` to match the published curve (:data:`FIG_A3_DIGITISED`) rather than the text.
    """
    result = simulate(
        FIG_A3_V,
        FIG_A3_P,
        steps,
        n_graph_seeds=n_graph_seeds,
        n_sample_seeds=n_sample_seeds,
        seed=seed,
        exact=exact,
        bfs_graph=bfs_graph,
    )
    return FigureA3(result=result, regimes=dict(FIG_A3_REGIMES))
