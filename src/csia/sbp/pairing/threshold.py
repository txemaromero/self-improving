"""Top-k neighbours -> candidate pairs D_ST (Eq. 3.2, memoria.txt L2208-2210; App. B.1.1, L4904-4905).

    D_ST = {(d1, d2) in D_pretrain x D_pretrain : <d1, d2> > alpha},   alpha = 0.75 "at all scales"

The inequality is strict. Pairs keep the order of the top-k rows: d1 ascending, then similarity descending,
so a ``d1`` may have several ``d2`` (§3.3.2, L2225-2226). On disk they are JSONL records
``{"d1": int, "d2": int, "sim": float}``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]

ALPHA = 0.75  # App. B.1.1 (L4904-4905): "select pairs whose similarity score exceeds 0.75"


@dataclass
class PairArrays:
    d1: IntArray
    d2: IntArray
    sim: FloatArray

    def __len__(self) -> int:
        return int(self.d1.shape[0])

    def take(self, mask_or_index: npt.ArrayLike) -> PairArrays:
        sel = np.asarray(mask_or_index)
        return PairArrays(self.d1[sel], self.d2[sel], self.sim[sel])

    @classmethod
    def empty(cls) -> PairArrays:
        return cls(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))

    @classmethod
    def concat(cls, parts: Iterable[PairArrays]) -> PairArrays:
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.empty()
        return cls(
            np.concatenate([p.d1 for p in parts]),
            np.concatenate([p.d2 for p in parts]),
            np.concatenate([p.sim for p in parts]),
        )

    def records(self) -> Iterable[dict[str, int | float]]:
        for a, b, s in zip(self.d1.tolist(), self.d2.tolist(), self.sim.tolist(), strict=True):
            yield {"d1": int(a), "d2": int(b), "sim": float(s)}


def select_pairs(
    key_start: int,
    indices: npt.ArrayLike,
    scores: npt.ArrayLike,
    *,
    alpha: float = ALPHA,
    max_pairs_per_d1: int | None = None,
) -> PairArrays:
    """Pairs ``(key_start + row, indices[row, j])`` with ``scores[row, j] > alpha`` (strict, Eq. 3.2).

    Rows are top-k lists sorted best first; ``-1`` entries (padding) and self-pairs are ignored.
    ``max_pairs_per_d1`` keeps the most similar ones (not in the thesis; ``None`` = no cap).
    """
    idx = np.asarray(indices, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float32)
    d1 = np.arange(key_start, key_start + idx.shape[0], dtype=np.int64)[:, None]
    keep = (idx >= 0) & (idx != d1) & (sc > np.float32(alpha))
    if max_pairs_per_d1 is not None:
        keep &= np.cumsum(keep, axis=1) <= max_pairs_per_d1
    rows, cols = np.nonzero(keep)  # row-major: d1 ascending, then rank
    return PairArrays(rows.astype(np.int64) + key_start, idx[rows, cols], sc[rows, cols])


def cap_per_d1(pairs: PairArrays, max_pairs_per_d1: int | None) -> PairArrays:
    """Keep the first ``max_pairs_per_d1`` pairs of each d1 (pairs grouped by d1, best first)."""
    if max_pairs_per_d1 is None or not len(pairs):
        return pairs
    starts = np.r_[0, np.flatnonzero(np.diff(pairs.d1)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, len(pairs)]))
    rank = np.arange(len(pairs)) - group_start
    return pairs.take(rank < max_pairs_per_d1)


def drop_symmetric(pairs: PairArrays) -> PairArrays:
    """Keep the first occurrence of each unordered pair {d1, d2} (not in the thesis; off by default)."""
    if not len(pairs):
        return pairs
    lo, hi = np.minimum(pairs.d1, pairs.d2), np.maximum(pairs.d1, pairs.d2)
    _, first = np.unique(np.stack([lo, hi], axis=1), axis=0, return_index=True)
    return pairs.take(np.sort(first))


def write_pairs(path: str | Path, pairs: PairArrays) -> int:
    """Write ``{"d1", "d2", "sim"}`` JSONL atomically; returns the number of pairs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in pairs.records():
            fh.write(json.dumps(rec) + "\n")
    tmp.replace(p)
    return len(pairs)


def read_pairs(path: str | Path) -> PairArrays:
    d1: list[int] = []
    d2: list[int] = []
    sim: list[float] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                d1.append(int(rec["d1"]))
                d2.append(int(rec["d2"]))
                sim.append(float(rec["sim"]))
    return PairArrays(np.asarray(d1, np.int64), np.asarray(d2, np.int64), np.asarray(sim, np.float32))
