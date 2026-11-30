"""Step 2 — synthesizer-tuning (§3.3.2, Eq. 3.3, Ap. B.1.1).

p_θ(d2 | d1) is trained on the pairs D_ST mined by :mod:`csia.sbp.pairing`, initialised "at the
pretrained checkpoint (3.1)" (the repetition baseline of this run). Paper recipe (Ap. B.1.1): "constant
learning rate of 5e-6 and a batch size of 16M tokens per step. We initially attempted cosine decay with a
larger learning rate but found that a small, constant learning rate produces higher-quality generated
text." Each d1 may appear with several d2.

The thesis gives neither the number of steps nor the optimizer; by default one epoch over D_ST with
snapshots for the per-checkpoint Pair-novelty measurement (DECISIONS D-SBP-10). Sequences are padded to the
context rather than packed, so "16M tokens per step" is the nominal ``batch_size × context``
(2,048 × 8,192, DECISIONS D-SBP-15).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from csia.core.data import PackedDataset, read_jsonl
from csia.core.logging import MetricsLogger
from csia.core.train import TrainConfig, Trainer, TrainResult
from csia.core.train.masking import IGNORE_INDEX
from csia.core.train.sources import Example
from csia.sbp.synth.format import SYNTH_CONTEXT, build_pair_example

PAIRS = "pairs"

SYNTH_TUNE_LR = 5e-6  # Ap. B.1.1: constant learning rate
SYNTH_TUNE_TOKENS_PER_STEP = 16_000_000  # Ap. B.1.1: 16M tokens per step


def strip_eos(ids: npt.NDArray[np.int64], eos_id: int | None) -> npt.NDArray[np.int64]:
    if eos_id is not None and len(ids) and int(ids[-1]) == eos_id:
        return ids[:-1]
    return ids


class PairSource:
    """Lazy training source over (d1, d2) document-id pairs of a packed D_pretrain.

    Document ``i`` of the packed directory is the D_pretrain document with id ``i`` (dense ids, packed in
    order); the EOS appended by packing is removed before building ``d1 <sep> d2 <eos>``.
    """

    def __init__(
        self,
        name: str,
        docs: PackedDataset,
        pairs: npt.NDArray[np.int64],
        *,
        sep_id: int,
        eos_id: int,
        pad_id: int,
        seq_len: int = SYNTH_CONTEXT,
    ) -> None:
        if len(pairs) == 0:
            raise ValueError("D_ST is empty: no pair passed the similarity threshold and the dedup filter")
        if pairs.max() >= docs.n_docs:
            raise ValueError("a pair refers to a document id outside D_pretrain")
        self.name = name
        self.docs = docs
        self.pairs = pairs
        self.sep_id, self.eos_id, self.pad_id = sep_id, eos_id, pad_id
        self.seq_len = seq_len
        self.doc_eos = docs.meta.get("eos_id")

    def __len__(self) -> int:
        return len(self.pairs)

    def sequence(self, index: int) -> tuple[list[int], list[int]]:
        a, b = (int(x) for x in self.pairs[index])
        d1 = strip_eos(self.docs.doc(a), self.doc_eos).tolist()
        d2 = strip_eos(self.docs.doc(b), self.doc_eos).tolist()
        return build_pair_example(d1, d2, sep_id=self.sep_id, eos_id=self.eos_id, context=self.seq_len)

    def example(self, index: int) -> Example:
        ids, labels = self.sequence(index)
        out_ids = np.full(self.seq_len, self.pad_id, dtype=np.int64)
        out_labels = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)
        mask = np.zeros(self.seq_len, dtype=np.int64)
        out_ids[: len(ids)] = ids
        out_labels[: len(labels)] = labels
        mask[: len(ids)] = 1
        return {"input_ids": out_ids, "labels": out_labels, "attention_mask": mask}


def load_pairs(path: str | Path, *, max_pairs: int | None = None) -> npt.NDArray[np.int64]:
    """``pairs.jsonl`` records ``{"d1": int, "d2": int, "sim": float}`` → array of shape (n, 2)."""
    rows: list[tuple[int, int]] = []
    for rec in read_jsonl(path):
        rows.append((int(rec["d1"]), int(rec["d2"])))
        if max_pairs is not None and len(rows) >= max_pairs:
            break
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def run_synth_tune(
    model: Any,
    tokenizer: Any,
    docs: PackedDataset,
    pairs: npt.NDArray[np.int64],
    train_cfg: TrainConfig,
    out_dir: str | Path,
    *,
    sep_id: int,
    logger: MetricsLogger | None = None,
    resume: bool = True,
) -> tuple[TrainResult, list[Path]]:
    """Train on D_ST; returns the result and the snapshot directories (final model last)."""
    source = PairSource(
        PAIRS,
        docs,
        pairs,
        sep_id=sep_id,
        eos_id=int(tokenizer.eos_token_id),
        pad_id=int(tokenizer.pad_token_id),
        seq_len=train_cfg.seq_len,
    )
    cfg = train_cfg
    if cfg.mixture and set(cfg.mixture) != {PAIRS}:
        cfg = cfg.model_copy(update={"mixture": {PAIRS: 1.0}})
    trainer = Trainer(model, cfg, {PAIRS: source}, out_dir, tokenizer=tokenizer, logger=logger)
    result = trainer.train(resume=resume)
    snaps = trainer.snapshots()
    if result.final_dir:
        snaps.append(Path(result.final_dir))
    return result, snaps


def snapshot_tokens(paths: Iterable[Path]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for p in paths:
        meta = p / "snapshot.json"
        out[p.name] = (
            int(json.loads(meta.read_text(encoding="utf-8"))["tokens_seen"]) if meta.exists() else None
        )
    return out
