"""Continued pretraining on a synthetic (or raw) corpus with replay (Ap. A.2).

Paper recipe (Ap. A.2): Llama 3 8B Base, full-parameter FSDP, context 2048, batch 16, 5% linear warmup +
cosine, peak lr 5e-6, 2 epochs over the EntiGraph corpus, replay 0.1 — for each batch a biased coin
loads RedPajama with probability 0.1. Raw CPT: 4 epochs, replay 0.1 (tuned on validation, Ap. A.2).
These values live in ``configs/entigraph/*_paper.yaml``; this module is the generic machinery.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from csia.core.data import PackedDataset, PackStats, pack_documents, read_sharded_jsonl
from csia.core.logging import MetricsLogger
from csia.core.models import TokenizerConfig, build_tokenizer, reload_tokenizer
from csia.core.train import PackedBlockSource, TrainConfig, Trainer, TrainResult
from csia.entigraph.data.schema import Corpus

__all__ = ["TokenizerConfig", "build_tokenizer", "reload_tokenizer"]  # re-exported from core

SYNTHETIC = "synthetic"
REPLAY = "replay"


def synthetic_texts(corpus_dir: str | Path) -> Iterator[str]:
    for rec in read_sharded_jsonl(corpus_dir):
        yield rec["text"]


def raw_texts(corpus: Corpus) -> Iterator[str]:
    """Raw CPT trains on the source articles themselves (§2.4.1)."""
    for a in corpus:
        yield a.content


def pack_texts(
    texts: Iterable[str], tokenizer: Any, out_dir: str | Path, *, max_tokens: int | None = None
) -> PackStats:
    """Tokenize documents (EOS-separated) into ``tokens.bin``; stop once ``max_tokens`` are packed."""
    eos = tokenizer.eos_token_id

    def docs() -> Iterator[list[int]]:
        total = 0
        for t in texts:
            ids = list(tokenizer(t, add_special_tokens=False)["input_ids"])
            yield ids
            total += len(ids) + 1
            if max_tokens is not None and total >= max_tokens:
                return

    return pack_documents(docs(), out_dir, vocab_size=len(tokenizer), eos_id=eos)


def run_cpt(
    model: Any,
    tokenizer: Any,
    synthetic_bin: str | Path,
    replay_bin: str | Path | None,
    train_cfg: TrainConfig,
    out_dir: str | Path,
    *,
    logger: MetricsLogger | None = None,
    resume: bool = True,
) -> TrainResult:
    sources: dict[str, Any] = {
        SYNTHETIC: PackedBlockSource(SYNTHETIC, PackedDataset(synthetic_bin), train_cfg.seq_len)
    }
    if replay_bin is not None and train_cfg.mixture.get(REPLAY, 0.0) > 0:
        sources[REPLAY] = PackedBlockSource(REPLAY, PackedDataset(replay_bin), train_cfg.seq_len)
    elif train_cfg.mixture.get(REPLAY, 0.0) > 0:
        raise ValueError("train.mixture gives replay a weight but no replay data was prepared")
    cfg = train_cfg
    if REPLAY not in sources and cfg.mixture:
        cfg = cfg.model_copy(update={"mixture": {SYNTHETIC: 1.0}})
    trainer = Trainer(model, cfg, sources, out_dir, tokenizer=tokenizer, logger=logger)
    return trainer.train(resume=resume)
