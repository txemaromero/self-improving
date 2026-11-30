"""Llama-3-style transformer with QK-norm (§3.4.1, Table B.9).

The thesis' architecture: pre-norm RMSNorm in attention and FFN, SwiGLU, grouped-query attention, RoPE
(θ = 5e5), QK-norm, context 4,096, vocabulary 49,152. transformers' ``Qwen3`` model implements exactly
these components (RMSNorm over each head's dimension on queries and keys before RoPE, SDPA attention), so
we instantiate it with the thesis' sizes instead of maintaining a parallel implementation; the checkpoints
are standard ``PreTrainedModel`` directories that vLLM can serve (DECISIONS D-SBP-12).

Sizes (Table B.9; ``head_dim`` = d_model / heads = 128):

==========  ======  =======  =====  ========  =======  =====  =====
size        layers  d_model  heads  kv heads  d_ffn    vocab  ctx
==========  ======  =======  =====  ========  =======  =====  =====
3B          26      3,072    24     8         8,064    49152  4096
6B          32      4,096    32     8         13,056   49152  4096
==========  ======  =======  =====  ========  =======  =====  =====

``tiny`` (smoke) and ``small`` (dev, ~200M parameters) are our own.
Initialisation (normal, std 0.02), untied embeddings and RMSNorm ε = 1e-5 are not specified by the thesis
(DECISIONS D-SBP-1).
"""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import Field
from transformers import Qwen3Config, Qwen3ForCausalLM

from csia.core.config.schema import StrictModel

Size = Literal["tiny", "small", "3b", "6b", "custom"]

ROPE_THETA = 5e5  # §3.4.1
CONTEXT = 4096  # §3.4.1, Table B.9
VOCAB = 49_152  # §3.4.1, Table B.9

PRESETS: dict[str, dict[str, int]] = {
    "3b": {"layers": 26, "d_model": 3072, "heads": 24, "kv_heads": 8, "d_ffn": 8064},  # Table B.9
    "6b": {"layers": 32, "d_model": 4096, "heads": 32, "kv_heads": 8, "d_ffn": 13056},  # Table B.9
    "small": {"layers": 12, "d_model": 1024, "heads": 16, "kv_heads": 4, "d_ffn": 2816},  # ours (dev)
    "tiny": {"layers": 2, "d_model": 128, "heads": 4, "kv_heads": 2, "d_ffn": 352},  # ours (smoke)
}


class ArchConfig(StrictModel):
    size: Size = "tiny"
    layers: int | None = Field(default=None, gt=0)  # override / custom
    d_model: int | None = Field(default=None, gt=0)
    heads: int | None = Field(default=None, gt=0)
    kv_heads: int | None = Field(default=None, gt=0)
    d_ffn: int | None = Field(default=None, gt=0)
    vocab_size: int = Field(default=VOCAB, gt=0)
    context: int = Field(default=CONTEXT, gt=0)
    rope_theta: float = ROPE_THETA
    rms_norm_eps: float = 1e-5
    init_std: float = 0.02
    tie_embeddings: bool = False
    init_seed: int = 0

    def resolved(self) -> dict[str, int]:
        base = dict(PRESETS.get(self.size, {}))
        for k in ("layers", "d_model", "heads", "kv_heads", "d_ffn"):
            v = getattr(self, k)
            if v is not None:
                base[k] = v
        missing = {"layers", "d_model", "heads", "kv_heads", "d_ffn"} - set(base)
        if missing:
            raise ValueError(f"architecture size {self.size!r} needs {sorted(missing)}")
        if base["d_model"] % base["heads"] or base["heads"] % base["kv_heads"]:
            raise ValueError("d_model must divide by heads and heads by kv_heads")
        return base


def hf_config(
    cfg: ArchConfig,
    *,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> Qwen3Config:
    a = cfg.resolved()
    return Qwen3Config(
        vocab_size=cfg.vocab_size,
        hidden_size=a["d_model"],
        intermediate_size=a["d_ffn"],
        num_hidden_layers=a["layers"],
        num_attention_heads=a["heads"],
        num_key_value_heads=a["kv_heads"],
        head_dim=a["d_model"] // a["heads"],
        max_position_embeddings=cfg.context,
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
        rms_norm_eps=cfg.rms_norm_eps,
        initializer_range=cfg.init_std,
        tie_word_embeddings=cfg.tie_embeddings,
        attention_bias=False,
        use_sliding_window=False,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )


def build_model(cfg: ArchConfig, **token_ids: int | None) -> Qwen3ForCausalLM:
    torch.manual_seed(cfg.init_seed)
    return Qwen3ForCausalLM(hf_config(cfg, **token_ids))


def count_parameters_analytically(cfg: ArchConfig) -> int:
    """Parameter count without instantiating the model (3B/6B do not fit a laptop)."""
    a = cfg.resolved()
    d, f, h, kv = a["d_model"], a["d_ffn"], a["heads"], a["kv_heads"]
    hd = d // h
    attn = d * h * hd + 2 * d * kv * hd + h * hd * d + 2 * hd  # q, k, v, o + q_norm/k_norm
    mlp = 3 * d * f  # SwiGLU: gate, up, down
    per_layer = attn + mlp + 2 * d  # two RMSNorms
    emb = cfg.vocab_size * d
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    return a["layers"] * per_layer + emb + head + d  # + final norm
