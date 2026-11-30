"""Theoretical analysis of EntiGraph scaling (thesis §2.7, Ap. A.5).

* :mod:`.toy_model`: the random-graph memorisation model of §2.7.1, its exact conditional expectation and the
  Fig. A.3 setting.
* :mod:`.bounds`: Definition 2 / Theorem 1 (§2.7.2) and the mixture-of-exponentials formulas
  (§2.7.3, Ap. A.5).
* :mod:`.mixture_exp_fit`: the three-term fit of Ap. A.5.1 and the thesis' fitted curve.
"""

from csia.entigraph.theory.bounds import (
    C_LB,
    C_UB,
    C_lambda,
    TheoremBounds,
    bounds,
    branching_process_accuracy,
    extinction_probability,
    mixture_of_exponentials,
    progeny_distribution,
    survival_probability,
)
from csia.entigraph.theory.mixture_exp_fit import (
    THESIS_FIT,
    THESIS_FIT_SOURCE,
    THESIS_MAX_TOKENS_M,
    MixtureExpFit,
    MixtureExpParams,
    fit_mixture_exp,
)
from csia.entigraph.theory.toy_model import (
    FIG_A3_DIGITISED,
    FIG_A3_P,
    FIG_A3_REGIMES,
    FIG_A3_STEPS,
    FIG_A3_V,
    BFSForest,
    FigureA3,
    MixtureComponents,
    SimulationResult,
    accuracy_curve,
    accuracy_curve_current_graph,
    bfs_forest,
    empirical_mixture,
    entry_times,
    exact_accuracy,
    figure_a3,
    sample_graph,
    sample_pairs,
    simulate,
)

__all__ = [
    "C_LB",
    "C_UB",
    "FIG_A3_DIGITISED",
    "FIG_A3_P",
    "FIG_A3_REGIMES",
    "FIG_A3_STEPS",
    "FIG_A3_V",
    "THESIS_FIT",
    "THESIS_FIT_SOURCE",
    "THESIS_MAX_TOKENS_M",
    "BFSForest",
    "C_lambda",
    "FigureA3",
    "MixtureComponents",
    "MixtureExpFit",
    "MixtureExpParams",
    "SimulationResult",
    "TheoremBounds",
    "accuracy_curve",
    "accuracy_curve_current_graph",
    "bfs_forest",
    "bounds",
    "branching_process_accuracy",
    "empirical_mixture",
    "entry_times",
    "exact_accuracy",
    "extinction_probability",
    "figure_a3",
    "fit_mixture_exp",
    "mixture_of_exponentials",
    "progeny_distribution",
    "sample_graph",
    "sample_pairs",
    "simulate",
    "survival_probability",
]
