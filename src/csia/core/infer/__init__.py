"""Sampling / inference (docs/ARCHITECTURE.md §3.7)."""

from csia.core.infer.base import Generator, Prompt, Sample, SamplingParams, truncate_at_stop
from csia.core.infer.hf import ForbidTokensProcessor, HFGenerator

__all__ = [
    "ForbidTokensProcessor",
    "Generator",
    "HFGenerator",
    "Prompt",
    "Sample",
    "SamplingParams",
    "truncate_at_stop",
]
