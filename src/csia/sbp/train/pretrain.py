"""Pretraining the three compute-matched arms (§3.4.2).

Recipe shared by the baseline, the oracle and SBP ("we adhere to this hyperparameter throughout the paper,
including the SBP experiment"): batch 2,048 × context 4,096 = 8M tokens per step; "a cosine learning rate
scale with a 5% warmup to a peak learning rate of 1e-2, followed by subsequent decay to 5e-5 towards the
end". AdamW (0.9, 0.95), weight decay 0.1 and clipping 1.0 are not in the thesis (DECISIONS D-SBP-1).
These values live in ``configs/sbp/*_paper.yaml``; this module is the machinery.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from csia.core.data import PackedDataset, PackStats, pack_documents
from csia.core.logging import MetricsLogger
from csia.core.train import PackedBlockSource, TrainConfig, Trainer, TrainResult
from csia.sbp.synth.provenance import write_provenance
from csia.sbp.train.compute_matched import REAL, SYNTHETIC, CorpusMixture, MixtureConfig

PRETRAIN_BATCH = 2048  # §3.4.2
PRETRAIN_CONTEXT = 4096  # §3.4.2
PEAK_LR = 1e-2  # §3.4.2
FINAL_LR = 5e-5  # §3.4.2
WARMUP_RATIO = 0.05  # §3.4.2
REPETITIONS_BASELINE = 20  # §3.4.2


def pack_texts(texts: Iterable[str], tokenizer: Any, out_dir: str | Path) -> PackStats:
    """Documents in order, each followed by EOS (document ``i`` keeps id ``i``)."""
    eos = int(tokenizer.eos_token_id)

    def docs() -> Iterator[list[int]]:
        batch: list[str] = []
        for t in texts:
            batch.append(t)
            if len(batch) == 256:
                yield from tokenizer(batch, add_special_tokens=False)["input_ids"]
                batch.clear()
        if batch:
            yield from tokenizer(batch, add_special_tokens=False)["input_ids"]

    return pack_documents(docs(), out_dir, vocab_size=len(tokenizer), eos_id=eos)


def build_mixture(
    cfg: MixtureConfig,
    train_cfg: TrainConfig,
    real: PackedDataset,
    synthetic: PackedDataset | None = None,
) -> tuple[CorpusMixture, dict[str, PackedBlockSource]]:
    sources = {REAL: PackedBlockSource(REAL, real, train_cfg.seq_len)}
    synth_blocks = 0
    if synthetic is not None and cfg.synth_tokens > 0:
        sources[SYNTHETIC] = PackedBlockSource(SYNTHETIC, synthetic, train_cfg.seq_len)
        synth_blocks = len(sources[SYNTHETIC])
    plan = CorpusMixture(
        cfg,
        real_blocks=len(sources[REAL]),
        synth_blocks=synth_blocks,
        seq_len=train_cfg.seq_len,
        batch_size=train_cfg.batch_size,
        seed=train_cfg.seed,
    )
    return plan, {n: s for n, s in sources.items() if n in plan.names}


def run_pretrain(
    model: Any,
    tokenizer: Any,
    arm: str,
    mixture: MixtureConfig,
    train_cfg: TrainConfig,
    real_bin: str | Path,
    out_dir: str | Path,
    *,
    synthetic_bin: str | Path | None = None,
    d_pretrain_hash: str,
    logger: MetricsLogger | None = None,
    resume: bool = True,
) -> tuple[TrainResult, dict[str, Any]]:
    """Train one arm on its compute-matched stream; returns the result and the mixture summary."""
    synthetic = PackedDataset(synthetic_bin) if synthetic_bin is not None else None
    plan, sources = build_mixture(mixture, train_cfg, PackedDataset(real_bin), synthetic)
    trainer = Trainer(model, train_cfg, sources, out_dir, tokenizer=tokenizer, logger=logger, plan=plan)
    result = trainer.train(resume=resume)
    summary = plan.summary().to_dict()
    if result.final_dir:
        write_provenance(result.final_dir, role=arm, d_pretrain_hash=d_pretrain_hash, mixture=summary)
    for snap in trainer.snapshots():
        write_provenance(snap, role=arm, d_pretrain_hash=d_pretrain_hash)
    return result, summary
