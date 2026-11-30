"""Causal-LM training (docs/ARCHITECTURE.md §3.6)."""

from csia.core.train.config import BudgetConfig, OptimConfig, ScheduleConfig, TrainConfig
from csia.core.train.masking import (
    IGNORE_INDEX,
    build_sft_example,
    find_subsequence,
    mask_prefix,
    mask_through_marker,
)
from csia.core.train.schedule import lr_multiplier
from csia.core.train.sources import (
    MixturePlan,
    PackedBlockSource,
    SequenceListSource,
    StepDraw,
    StepPlanner,
    TrainSource,
)
from csia.core.train.trainer import Trainer, TrainResult, collate, supervised_tokens

__all__ = [
    "IGNORE_INDEX",
    "BudgetConfig",
    "MixturePlan",
    "OptimConfig",
    "PackedBlockSource",
    "ScheduleConfig",
    "SequenceListSource",
    "StepDraw",
    "StepPlanner",
    "TrainConfig",
    "TrainResult",
    "TrainSource",
    "Trainer",
    "build_sft_example",
    "collate",
    "find_subsequence",
    "lr_multiplier",
    "mask_prefix",
    "mask_through_marker",
    "supervised_tokens",
]
