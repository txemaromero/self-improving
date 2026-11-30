"""Instruction tuning on UltraChat: EntiGraph Instruct / Raw Instruct (§2.4.3, Ap. A.2).

Paper recipe (Ap. A.2): 1 epoch, batch 512, context 2048, linear warmup + cosine decay to 0, peak lr 5e-6,
Llama 3.1 8B Instruct chat template. Loss is computed on assistant turns only.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.logging import MetricsLogger
from csia.core.train import IGNORE_INDEX, SequenceListSource, TrainConfig, Trainer, TrainResult
from csia.entigraph.data.ultrachat import InstructDataConfig, Message

USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"


class InstructConfig(StrictModel):
    enabled: bool = False
    data: InstructDataConfig = Field(default_factory=InstructDataConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)


def simple_chat_prompt(user: str) -> str:
    """Fallback chat format for tokenizers without a chat template (smoke models)."""
    return f"{USER_TAG}\n{user}\n{ASSISTANT_TAG}\n"


def _ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_conversation(tokenizer: Any, messages: Sequence[Message]) -> tuple[list[int], list[int]]:
    """Token ids and labels with every non-assistant position masked (-100)."""
    if getattr(tokenizer, "chat_template", None):
        full: list[int] = list(
            tokenizer.apply_chat_template(list(messages), tokenize=True, return_dict=False)
        )
        labels = [IGNORE_INDEX] * len(full)
        for i, msg in enumerate(messages):
            if msg["role"] != "assistant":
                continue
            start = len(
                tokenizer.apply_chat_template(
                    list(messages[:i]), tokenize=True, add_generation_prompt=True, return_dict=False
                )
            )
            end = len(
                tokenizer.apply_chat_template(list(messages[: i + 1]), tokenize=True, return_dict=False)
            )
            labels[start:end] = full[start:end]
        return full, labels
    ids: list[int] = []
    labels = []
    for msg in messages:
        if msg["role"] == "assistant":
            span = [*_ids(tokenizer, msg["content"]), tokenizer.eos_token_id]
            ids += span
            labels += span
        else:
            span = _ids(tokenizer, simple_chat_prompt(msg["content"]))
            ids += span
            labels += [IGNORE_INDEX] * len(span)
    return ids, labels


def run_instruct(
    model: Any,
    tokenizer: Any,
    conversations: Iterable[Sequence[Message]],
    cfg: TrainConfig,
    out_dir: str | Path,
    *,
    logger: MetricsLogger | None = None,
    resume: bool = True,
) -> TrainResult:
    seqs = [encode_conversation(tokenizer, conv) for conv in conversations]
    seqs = [s for s in seqs if any(lab != IGNORE_INDEX for lab in s[1][: cfg.seq_len])]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    source = SequenceListSource("instruct", seqs, cfg.seq_len, pad)
    train_cfg = cfg.model_copy(update={"mixture": {}}) if cfg.mixture else cfg
    return Trainer(model, train_cfg, {"instruct": source}, out_dir, tokenizer=tokenizer, logger=logger).train(
        resume=resume
    )
