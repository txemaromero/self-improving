"""Build causal LMs from a config: tiny random models for ``smoke``, or load pretrained ones."""

from __future__ import annotations

from typing import Literal, cast

import torch
from pydantic import Field
from transformers import (
    AutoModelForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedModel,
)

from csia.core.config.schema import StrictModel


class ModelConfig(StrictModel):
    """Either ``pretrained`` (a local path or hub id, for dev/paper) or an architecture to build."""

    pretrained: str | None = None
    arch: Literal["gpt2", "llama"] = "gpt2"
    vocab_size: int = Field(default=4096, gt=0)
    d_model: int = Field(default=256, gt=0)
    n_layers: int = Field(default=4, gt=0)
    n_heads: int = Field(default=4, gt=0)
    n_kv_heads: int | None = None  # llama only (GQA)
    d_ff: int | None = None
    max_seq_len: int = Field(default=512, gt=0)
    tie_embeddings: bool = True
    rope_theta: float = 10_000.0
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    init_seed: int = 0


def _dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def build_causal_lm(
    cfg: ModelConfig,
    *,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> PreTrainedModel:
    if cfg.pretrained:
        loaded = AutoModelForCausalLM.from_pretrained(cfg.pretrained, dtype=_dtype(cfg.dtype))
        return cast(PreTrainedModel, loaded)
    torch.manual_seed(cfg.init_seed)
    model: PreTrainedModel
    if cfg.arch == "gpt2":
        gcfg = GPT2Config(
            vocab_size=cfg.vocab_size,
            n_positions=cfg.max_seq_len,
            n_embd=cfg.d_model,
            n_layer=cfg.n_layers,
            n_head=cfg.n_heads,
            n_inner=cfg.d_ff,
            resid_pdrop=cfg.dropout,
            embd_pdrop=cfg.dropout,
            attn_pdrop=cfg.dropout,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=cfg.tie_embeddings,
        )
        model = GPT2LMHeadModel(gcfg)
    else:
        lcfg = LlamaConfig(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.d_model,
            intermediate_size=cfg.d_ff or 4 * cfg.d_model,
            num_hidden_layers=cfg.n_layers,
            num_attention_heads=cfg.n_heads,
            num_key_value_heads=cfg.n_kv_heads or cfg.n_heads,
            max_position_embeddings=cfg.max_seq_len,
            rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
            attention_dropout=cfg.dropout,
            tie_word_embeddings=cfg.tie_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        model = LlamaForCausalLM(lcfg)
    torch.nn.Module.to(model, _dtype(cfg.dtype))
    return model


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
