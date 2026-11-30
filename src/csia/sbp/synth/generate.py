"""Step 3 — synthesis at scale (§3.3.2, Ap. B.1.1).

Hierarchical sampling: "Sample the seed document d1 from Dpretrain uniformly at random; Sample synthesized
document d2 from pθST(·|d1)", decoded "with temperature 1.0 and top_p threshold 0.9" with vLLM (the
``transformers`` generator is the CPU fallback). "We apply rule-based filtering to remove synthesized
documents containing repeated occurrences of 13-token shingles, effectively eliminating texts with
repetition failures."

Not in the thesis (DECISIONS D-SBP-15): d1 is drawn from a seeded permutation of D_pretrain, cycled when
more seeds than documents are needed (uniform marginally, fewer duplicate seeds than i.i.d. draws); the
repetition filter runs on the synthesizer's own token ids; documents that stop at ``max_new_tokens``
without EOS are kept (the thesis does not mention truncation).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import PackedDataset, ShardedJsonlWriter
from csia.core.infer import Generator, SamplingParams
from csia.core.repro import derive_seed
from csia.core.text.ngrams import has_shingle_repetition
from csia.core.text.normalize import normalize
from csia.sbp.synth.format import prompt_ids
from csia.sbp.synth.synthesizer_tune import strip_eos

TEMPERATURE = 1.0  # Ap. B.1.1
TOP_P = 0.9  # Ap. B.1.1
REPETITION_SHINGLE = 13  # Ap. B.1.1: 13-token shingles


class GenerateConfig(StrictModel):
    model: Literal["synthesizer"] = "synthesizer"  # the only allowed generator (no distillation, §3.2)
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    max_new_tokens: int = Field(default=4096, gt=0)  # d2 ≤ 4,096 tokens like the real documents (§3.4.1)
    max_d1_tokens: int = Field(default=4096, gt=0)
    batch_size: int = Field(default=8, gt=0)
    min_tokens: int = Field(default=1, ge=0)
    repetition_shingle: int = Field(default=REPETITION_SHINGLE, gt=0)
    repetition_unit: Literal["tokens", "words"] = "tokens"
    max_attempts_factor: float = Field(default=4.0, gt=0)  # give up after factor × expected documents
    backend: Literal["hf", "vllm"] = "hf"


@dataclass
class SynthesisStats:
    attempted: int = 0
    kept: int = 0
    rejected_repetition: int = 0
    rejected_short: int = 0
    tokens: int = 0
    finish: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "attempted": self.attempted,
            "kept": self.kept,
            "rejected_repetition": self.rejected_repetition,
            "rejected_short": self.rejected_short,
            "tokens": self.tokens,
            "repetition_rate": self.rejected_repetition / max(1, self.attempted),
            "finish": dict(self.finish),
        }


def seed_order(n_docs: int, seed: int) -> Iterator[int]:
    """d1 ids: successive seeded permutations of D_pretrain."""
    cycle = 0
    while True:
        rng = np.random.default_rng(derive_seed(seed, "sbp-d1-order", cycle))
        yield from (int(i) for i in rng.permutation(n_docs))
        cycle += 1


def is_repetition_failure(token_ids: list[int], text: str, cfg: GenerateConfig) -> bool:
    if cfg.repetition_unit == "words":
        return has_shingle_repetition(normalize(text).split(), cfg.repetition_shingle)
    return has_shingle_repetition(token_ids, cfg.repetition_shingle)


def synthesize(
    generator: Generator,
    docs: PackedDataset,
    cfg: GenerateConfig,
    out_dir: str | Path,
    *,
    sep_id: int,
    target_tokens: int | None = None,
    target_docs: int | None = None,
    seed: int = 0,
) -> SynthesisStats:
    """Generate until ``target_tokens`` (or ``target_docs``) filtered documents are written.

    Output: sharded JSONL ``{"id", "d1", "text", "num_tokens", "finish_reason"}``.
    """
    if target_tokens is None and target_docs is None:
        raise ValueError("give target_tokens or target_docs")
    doc_eos = docs.meta.get("eos_id")
    mean_len = max(1.0, float(np.mean(docs.doc_lengths()))) if docs.n_docs else 1.0
    expected = target_docs if target_docs is not None else int(np.ceil((target_tokens or 0) / mean_len))
    max_attempts = max(cfg.batch_size, int(np.ceil(cfg.max_attempts_factor * max(1, expected))))
    order = seed_order(docs.n_docs, seed)
    stats = SynthesisStats()
    params_base = SamplingParams(
        n=1, temperature=cfg.temperature, top_p=cfg.top_p, max_new_tokens=cfg.max_new_tokens, seed=None
    )

    def done() -> bool:
        if target_docs is not None and stats.kept >= target_docs:
            return True
        return target_tokens is not None and stats.tokens >= target_tokens

    with ShardedJsonlWriter(out_dir, metadata={"kind": "sbp-synthetic"}) as w:
        round_ = 0
        while not done() and stats.attempted < max_attempts:
            d1_ids = [next(order) for _ in range(cfg.batch_size)]
            prompts = [
                prompt_ids(strip_eos(docs.doc(i), doc_eos).tolist()[: cfg.max_d1_tokens], sep_id=sep_id)
                for i in d1_ids
            ]
            params = SamplingParams(
                **{**params_base.__dict__, "seed": derive_seed(seed, "sbp-generate", round_) % (2**31)}
            )
            outs = generator.generate(prompts, params)
            round_ += 1
            for d1, samples in zip(d1_ids, outs, strict=True):
                s = samples[0]
                stats.attempted += 1
                stats.finish[s.finish_reason] = stats.finish.get(s.finish_reason, 0) + 1
                ids = list(s.token_ids)
                if len(ids) < max(1, cfg.min_tokens) or not s.text.strip():
                    stats.rejected_short += 1
                    continue
                if is_repetition_failure(ids, s.text, cfg):
                    stats.rejected_repetition += 1
                    continue
                w.write(
                    {
                        "id": stats.kept,
                        "d1": d1,
                        "text": s.text,
                        "num_tokens": len(ids),
                        "finish_reason": s.finish_reason,
                    }
                )
                stats.kept += 1
                stats.tokens += len(ids)
                if done():
                    break
    return stats
