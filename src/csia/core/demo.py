"""Phase-1 acceptance demo: train a tiny causal LM on CPU and check that the loss goes down.

Everything is local and deterministic: a synthetic corpus with learnable structure, a BPE tokenizer
trained on it, a packed ``.bin`` dataset, and a randomly initialised GPT-2-style model.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from typing import Any

from pydantic import Field

from csia.core.config.schema import ExperimentConfig, StrictModel
from csia.core.data import PackedDataset, pack_documents
from csia.core.logging import MetricsLogger
from csia.core.models import (
    ModelConfig,
    build_causal_lm,
    count_parameters,
    save_tokenizer,
    train_bpe_tokenizer,
)
from csia.core.repro import derive_seed, seed_everything
from csia.core.run import prepare_run_dir
from csia.core.train import PackedBlockSource, TrainConfig, Trainer, TrainResult

_SUBJECTS = [
    "the cat",
    "a dog",
    "the model",
    "my friend",
    "the teacher",
    "a robot",
    "the river",
    "an old map",
]
_VERBS = ["sees", "finds", "likes", "follows", "reads", "builds", "crosses", "draws"]
_OBJECTS = [
    "a red ball",
    "the blue sky",
    "a long story",
    "the small house",
    "a bright star",
    "the green field",
]


class TinyCorpusConfig(StrictModel):
    n_docs: int = Field(default=400, gt=0)
    sentences_per_doc: int = Field(default=8, gt=0)


class TinyLMConfig(ExperimentConfig):
    corpus: TinyCorpusConfig = Field(default_factory=TinyCorpusConfig)
    vocab_size: int = Field(default=512, gt=0)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)


def synthetic_corpus(cfg: TinyCorpusConfig, seed: int) -> list[str]:
    """Template sentences: grammatical structure a small model can learn quickly."""
    rng = random.Random(derive_seed(seed, "tiny-corpus"))
    docs = []
    for _ in range(cfg.n_docs):
        sents = [
            f"{rng.choice(_SUBJECTS).capitalize()} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)}."
            for _ in range(cfg.sentences_per_doc)
        ]
        docs.append(" ".join(sents))
    return docs


def run_tiny_lm(cfg: TinyLMConfig, *, resume: bool = True) -> dict[str, Any]:
    seed_everything(cfg.run.seed)
    run_dir = prepare_run_dir(cfg, "core")
    docs = synthetic_corpus(cfg.corpus, cfg.run.seed)
    tokenizer = train_bpe_tokenizer(docs, vocab_size=cfg.vocab_size)
    save_tokenizer(tokenizer, run_dir / "tokenizer")
    packed_dir = run_dir / "data" / "train"
    pack_documents(
        (tokenizer(d)["input_ids"] for d in docs),
        packed_dir,
        vocab_size=len(tokenizer),
        eos_id=tokenizer.eos_token_id,
    )
    model_cfg = cfg.model.model_copy(
        update={"vocab_size": len(tokenizer), "max_seq_len": max(cfg.model.max_seq_len, cfg.train.seq_len)}
    )
    model = build_causal_lm(
        model_cfg,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    source = PackedBlockSource("tiny", PackedDataset(packed_dir), cfg.train.seq_len)
    with MetricsLogger(run_dir / "metrics.jsonl", wandb=cfg.run.wandb, run_name=cfg.run.name) as logger:
        trainer = Trainer(model, cfg.train, {"tiny": source}, run_dir, tokenizer=tokenizer, logger=logger)
        result: TrainResult = trainer.train(resume=resume)
    first = result.losses[0][1] if result.losses else float("nan")
    summary = {
        "run_dir": str(run_dir),
        "parameters": count_parameters(model),
        "steps": result.steps,
        "tokens_seen": result.tokens_seen,
        "initial_loss": first,
        "final_loss": result.final_loss,
        "loss_decreased": bool(result.losses) and result.final_loss < first,
        "tokens_per_s": round(result.tokens_per_s, 1),
        "result": {k: v for k, v in asdict(result).items() if k != "losses"},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
