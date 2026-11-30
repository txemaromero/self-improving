"""SBP step 1: nearest-neighbour pairing (§3.3.2, App. B.1.1, Fig. B.1-B.2).

``run_pairing`` lives in :mod:`csia.sbp.pairing.pipeline` and is re-exported lazily, so that
``python -m csia.sbp.pairing.sharded`` (one ANN shard job) does not import the whole pipeline first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from csia.sbp.pairing.config import (
    AnalysisConfig,
    AnnConfig,
    DedupConfig,
    EmbeddingConfig,
    PairingConfig,
    ThresholdConfig,
)

if TYPE_CHECKING:
    from csia.sbp.pairing.pipeline import PairingResult, run_pairing

__all__ = [
    "AnalysisConfig",
    "AnnConfig",
    "DedupConfig",
    "EmbeddingConfig",
    "PairingConfig",
    "PairingResult",
    "ThresholdConfig",
    "run_pairing",
]


def __getattr__(name: str) -> Any:
    if name in ("run_pairing", "PairingResult"):
        from csia.sbp.pairing import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
