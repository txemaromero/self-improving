"""Loss masks: label ``-100`` marks positions that do not contribute to the loss.

* ``mask_prefix``: SFT on response only — s1 trains on reasoning trace + answer, not the question
  (Ap. B.4.5);
* ``mask_through_marker``: everything up to and including a marker is masked — SBP synthesizer-tuning
  trains only on d2 in ``d1 <sep> d2`` (Eq. 3.3).
"""

from __future__ import annotations

from collections.abc import Sequence

IGNORE_INDEX = -100


def mask_prefix(input_ids: Sequence[int], prefix_len: int) -> list[int]:
    if prefix_len < 0:
        raise ValueError("prefix_len must be >= 0")
    labels = list(input_ids)
    for i in range(min(prefix_len, len(labels))):
        labels[i] = IGNORE_INDEX
    return labels


def find_subsequence(seq: Sequence[int], sub: Sequence[int], start: int = 0) -> int:
    """Index of the first occurrence of ``sub`` in ``seq`` at or after ``start``, or -1."""
    n, m = len(seq), len(sub)
    if m == 0:
        return start if start <= n else -1
    first = sub[0]
    for i in range(start, n - m + 1):
        if seq[i] == first and list(seq[i : i + m]) == list(sub):
            return i
    return -1


def mask_through_marker(
    input_ids: Sequence[int], marker: Sequence[int], *, include_marker: bool = True
) -> list[int]:
    """Mask positions up to the first ``marker`` (inclusive by default). Error if the marker is absent."""
    pos = find_subsequence(input_ids, marker)
    if pos == -1:
        raise ValueError("marker not found in input_ids; refusing to train on an unmasked sequence")
    return mask_prefix(input_ids, pos + (len(marker) if include_marker else 0))


def build_sft_example(prompt_ids: Sequence[int], response_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    """Concatenate prompt and response; loss only on the response."""
    ids = [*prompt_ids, *response_ids]
    return ids, mask_prefix(ids, len(prompt_ids))
