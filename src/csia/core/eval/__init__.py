"""Evaluation helpers (docs/ARCHITECTURE.md §3.8)."""

from csia.core.eval.bootstrap import CI, bootstrap_ci, paired_bootstrap_diff
from csia.core.eval.parsers import (
    parse_aime_integer,
    parse_boxed,
    parse_final_choice,
    parse_multi_choice,
    parse_yes_no,
)
from csia.core.eval.references import Measured, ReferenceValue, Report, load_references
from csia.core.eval.registry import Benchmark, get_benchmark, list_benchmarks, register_benchmark
from csia.core.eval.voting import majority_vote, random_valid_choice

__all__ = [
    "CI",
    "Benchmark",
    "Measured",
    "ReferenceValue",
    "Report",
    "bootstrap_ci",
    "get_benchmark",
    "list_benchmarks",
    "load_references",
    "majority_vote",
    "paired_bootstrap_diff",
    "parse_aime_integer",
    "parse_boxed",
    "parse_final_choice",
    "parse_multi_choice",
    "parse_yes_no",
    "random_valid_choice",
    "register_benchmark",
]
