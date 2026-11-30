"""Train byte-level BPE tokenizers locally (no downloads).

Used for ``smoke`` runs (docs/DECISIONS.md D-ENV-2: huggingface.co is unreachable from the dev
machine) and by SBP, which trains its own 49,152-token BPE on D_pretrain (§3.4.1).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import Field
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from csia.core.config.schema import StrictModel

EOS = "<|endoftext|>"
PAD = "<|pad|>"


def train_bpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int,
    special_tokens: Sequence[str] = (),
    min_frequency: int = 2,
    show_progress: bool = False,
) -> PreTrainedTokenizerFast:
    """Byte-level BPE with ``<|endoftext|>`` (BOS/EOS) and ``<|pad|>`` plus ``special_tokens``."""
    specials = [EOS, PAD, *[t for t in special_tokens if t not in (EOS, PAD)]]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=EOS,
        eos_token=EOS,
        pad_token=PAD,
        additional_special_tokens=[t for t in specials if t not in (EOS, PAD)],
    )
    return hf


def save_tokenizer(tokenizer: PreTrainedTokenizerFast, directory: str | Path) -> None:
    tokenizer.save_pretrained(str(directory))


def load_tokenizer(directory: str | Path) -> PreTrainedTokenizerFast:
    return cast(PreTrainedTokenizerFast, PreTrainedTokenizerFast.from_pretrained(str(directory)))


class TokenizerConfig(StrictModel):
    """``pretrained``: the base model's tokenizer (dev/paper). ``bpe``: trained locally (smoke)."""

    kind: Literal["bpe", "pretrained"] = "bpe"
    path: str | None = None
    vocab_size: int = Field(default=2048, gt=0)
    special_tokens: list[str] = Field(default_factory=list)  # extra specials for the local BPE


def build_tokenizer(cfg: TokenizerConfig, texts: Iterable[str]) -> Any:
    """Load the pretrained tokenizer or train a byte-level BPE on ``texts``."""
    if cfg.kind == "pretrained":
        if not cfg.path:
            raise ValueError("tokenizer.kind=pretrained needs tokenizer.path")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok
    return train_bpe_tokenizer(texts, vocab_size=cfg.vocab_size, special_tokens=cfg.special_tokens)


def reload_tokenizer(cfg: TokenizerConfig, saved_dir: str | Path) -> Any:
    if cfg.kind == "pretrained":
        return build_tokenizer(cfg, [])
    return load_tokenizer(saved_dir)
