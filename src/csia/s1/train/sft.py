"""Supervised fine-tuning on reasoning traces (App. B.4.5).

Paper recipe: Qwen2.5-32B-Instruct, 5 epochs, batch 16 (315 steps), bf16, lr 1e-5 with 5% linear warmup
(16 steps) and cosine decay to 0, AdamW β1 = 0.9, β2 = 0.95, weight decay 1e-4; loss only on the reasoning
trace and the solution, never on the question; sequence length long enough not to truncate (the official
script uses ``block_size=32768``). 59K-full: batch 120. Values live in ``configs/s1/*_paper.yaml``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.logging import MetricsLogger
from csia.core.train import IGNORE_INDEX, SequenceListSource, TrainConfig, Trainer, TrainResult
from csia.s1.data.schema import S1Example
from csia.s1.prompts import DEFAULT_SYSTEM, training_text

SOURCE = "s1k"


class SFTConfig(StrictModel):
    train: TrainConfig = Field(default_factory=TrainConfig)
    system_prompt: str | None = DEFAULT_SYSTEM
    truncate: bool = False  # App. B.4.5: the sequence length must not truncate examples
    full_batch_size: int | None = Field(default=120, gt=0)  # App. B.4.5: batch 120 for the 59K-full ablation


def encode_example(tokenizer: Any, ex: S1Example, system: str | None) -> tuple[list[int], list[int]]:
    """Token ids and labels; every prompt position (system + question) is masked with -100."""
    if ex.thinking is None or ex.attempt is None:
        raise ValueError(f"example {ex.id} has no reasoning trace")
    prompt, completion = training_text(ex.question, ex.thinking, ex.attempt, system)
    p = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    c = list(tokenizer(completion, add_special_tokens=False)["input_ids"])
    return [*p, *c], [IGNORE_INDEX] * len(p) + c


def build_sequences(
    tokenizer: Any, examples: Sequence[S1Example], cfg: SFTConfig
) -> list[tuple[list[int], list[int]]]:
    seqs = [encode_example(tokenizer, ex, cfg.system_prompt) for ex in examples]
    too_long = [len(ids) for ids, _ in seqs if len(ids) > cfg.train.seq_len]
    if too_long and not cfg.truncate:
        raise ValueError(
            f"{len(too_long)} examples exceed seq_len={cfg.train.seq_len} (longest {max(too_long)} tokens); "
            "App. B.4.5 requires no truncation: raise sft.train.seq_len or set sft.truncate=true"
        )
    return seqs


def run_sft(
    model: Any,
    tokenizer: Any,
    examples: Sequence[S1Example],
    cfg: SFTConfig,
    out_dir: str | Path,
    *,
    logger: MetricsLogger | None = None,
    resume: bool = True,
) -> TrainResult:
    seqs = build_sequences(tokenizer, examples, cfg)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    source = SequenceListSource(SOURCE, seqs, cfg.train.seq_len, pad, truncate=cfg.truncate)
    train_cfg = cfg.train.model_copy(update={"mixture": {}}) if cfg.train.mixture else cfg.train
    return Trainer(model, train_cfg, {SOURCE: source}, out_dir, tokenizer=tokenizer, logger=logger).train(
        resume=resume
    )
