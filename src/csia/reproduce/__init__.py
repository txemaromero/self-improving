"""Reproduction of the thesis' tables and figures.

Every main result has an entry in ``results/<module>.yaml``: the ``csia`` commands that produce it at each
scale (smoke / dev / paper), the hardware, time and cost needed (cited from the thesis or estimated with a
stated basis, DECISIONS D-REP-*), and an *extractor* that rebuilds the table or figure from the run
directories. ``csia reproduce run <id> --scale S`` runs the commands and renders
``reports/<S>/<id>.{md,json,png}``; the measured values sit in their own column, never mixed with the
thesis' values (no fabricated results).

Unlike the four modules, this package is an orchestrator (like :mod:`csia.cli`): its extractors read the
modules' outputs and may import them.
"""

from csia.reproduce.registry import ResultSpec, ScalePlan, Step, load_registry

__all__ = ["ResultSpec", "ScalePlan", "Step", "load_registry"]
