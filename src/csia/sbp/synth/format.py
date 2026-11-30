"""Synthesizer-tuning sequences ``d1 <sep> d2 <eos>`` with the loss on d2 only (Eq. 3.3).

Eq. 3.3 maximises Σ log p_θ(d2 | d1), "summing over the log conditional probabilities corresponding to
tokens from document d2". The thesis does not give the concatenation format; we use a dedicated special
token ``<|sep|>`` (DECISIONS D-SBP-10). The final EOS belongs to d2 and is trained on, so the synthesizer
learns where a document ends. Context is capped at 8,192 tokens (§3.4.1); since both documents are
≤ 4,096 tokens, at most two tokens are cut from the end of d2.
"""

from __future__ import annotations

from collections.abc import Sequence

from csia.core.train.masking import IGNORE_INDEX, mask_through_marker

SEP = "<|sep|>"
SYNTH_CONTEXT = 8192  # §3.4.1: "we cap the context window of the synthesizer-tuning (3.3) step at 8,192"


def build_pair_example(
    d1: Sequence[int], d2: Sequence[int], *, sep_id: int, eos_id: int, context: int = SYNTH_CONTEXT
) -> tuple[list[int], list[int]]:
    """Token ids and labels of one pair. Labels are -100 on d1 and on the separator."""
    if not d1 or not d2:
        raise ValueError("both documents must be non-empty")
    if sep_id in d1:
        raise ValueError("d1 contains the separator token")
    ids = [*d1, sep_id, *d2, eos_id][:context]
    if len(ids) <= len(d1) + 1:
        raise ValueError(f"d1 ({len(d1)} tokens) leaves no room for d2 in a {context}-token context")
    labels = mask_through_marker(ids, [sep_id])
    return ids, labels


def prompt_ids(d1: Sequence[int], *, sep_id: int) -> list[int]:
    """Generation prompt: ``d1 <sep>`` (the synthesizer then writes d2)."""
    return [*d1, sep_id]


def supervised_fraction(labels: Sequence[int]) -> float:
    return sum(1 for t in labels if t != IGNORE_INDEX) / max(1, len(labels))
