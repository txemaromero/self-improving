"""Fig. B.2 support without LLM calls (App. B.1.1, memoria.txt L4905-4908; caption L4964-4967).

The thesis shows (a) a histogram of 100K subsampled neighbour pairs by similarity, and (b) the duplicate
rate and (c) the relevance rate of 1K pairs subsampled "around a specific similarity score", both judged
with the LM-as-judge metrics of §3.5.2. This module provides:

* :class:`Histogram`: exact streaming counts of similarity scores (all top-k candidates, or selected pairs).
  The thesis plotted a 100K subsample; exact counts have the same shape in expectation;
* :class:`BinSampler`: a uniform sample of up to ``per_bin`` candidate pairs per similarity bin, streamed
  over key shards (bottom-k random priorities), for an LLM judge written elsewhere;
* :func:`rates_by_bin`: per-bin fraction of a boolean judgement (duplicate, relevant, removed by the
  13-shingle rule, ...).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from csia.core.data import write_jsonl
from csia.sbp.pairing.config import AnalysisConfig
from csia.sbp.pairing.dedup_shingles import TextSource

FloatArray = npt.NDArray[np.float64]

# Inner products of identical unit vectors come out as 1.0000001 in float32; values that far above the top
# edge are counted in the top bin rather than as "above".
EDGE_TOL = 1e-5


def _snap_top(values: npt.ArrayLike, top: float) -> FloatArray:
    v = np.asarray(values, dtype=np.float64).ravel()
    return np.where((v > top) & (v <= top + EDGE_TOL), top, v)


def histogram_edges(lo: float, hi: float, bins: int) -> list[float]:
    return [float(x) for x in np.linspace(lo, hi, bins + 1)]


def sample_edges(lo: float, hi: float, width: float) -> list[float]:
    """Bin edges ``lo, lo + width, ..., hi`` (the last bin is shortened if needed)."""
    n = max(1, int(np.ceil((hi - lo) / width - 1e-9)))
    return [float(min(hi, round(lo + i * width, 10))) for i in range(n + 1)]


def bin_of(values: npt.ArrayLike, edges: list[float]) -> npt.NDArray[np.int64]:
    """Bin index per value (numpy convention: ``[lo, hi)``, last bin ``[lo, hi]``); -1 outside."""
    e = np.asarray(edges, dtype=np.float64)
    v = _snap_top(values, float(e[-1]))
    b = np.searchsorted(e, v, side="right").astype(np.int64) - 1
    b[v == e[-1]] = len(e) - 2
    b[(v < e[0]) | (v > e[-1])] = -1
    return b


@dataclass
class Histogram:
    edges: list[float]
    counts: list[int] = field(default_factory=list)
    below: int = 0
    above: int = 0

    def __post_init__(self) -> None:
        if not self.counts:
            self.counts = [0] * (len(self.edges) - 1)

    @property
    def total(self) -> int:
        return sum(self.counts) + self.below + self.above

    def add(self, values: npt.ArrayLike) -> None:
        v = _snap_top(values, self.edges[-1])
        if not v.size:
            return
        counts, _ = np.histogram(v, bins=np.asarray(self.edges))
        self.counts = [int(a + b) for a, b in zip(self.counts, counts.tolist(), strict=True)]
        self.below += int((v < self.edges[0]).sum())
        self.above += int((v > self.edges[-1]).sum())

    def to_json(self) -> dict[str, Any]:
        return {
            "edges": self.edges,
            "counts": self.counts,
            "below": self.below,
            "above": self.above,
            "total": self.total,
        }


class BinSampler:
    """Uniform sample without replacement of up to ``per_bin`` pairs per similarity bin, streamed.

    Each candidate gets a random priority; a bin keeps the ``per_bin`` smallest priorities seen so far
    (bottom-k sampling), so the result does not depend on how the stream is split into shards.
    """

    def __init__(self, edges: list[float], per_bin: int, seed: int = 0) -> None:
        self.edges = edges
        self.per_bin = per_bin
        self._rng = np.random.default_rng(seed)
        n_bins = len(edges) - 1
        self._prio = [np.zeros(0, np.float64) for _ in range(n_bins)]
        self._d1 = [np.zeros(0, np.int64) for _ in range(n_bins)]
        self._d2 = [np.zeros(0, np.int64) for _ in range(n_bins)]
        self._sim = [np.zeros(0, np.float32) for _ in range(n_bins)]
        self.seen = [0] * n_bins

    def add(self, d1: npt.ArrayLike, d2: npt.ArrayLike, sim: npt.ArrayLike) -> None:
        a = np.asarray(d1, dtype=np.int64).ravel()
        b = np.asarray(d2, dtype=np.int64).ravel()
        s = np.asarray(sim, dtype=np.float32).ravel()
        prio = self._rng.random(a.shape[0])
        bins = bin_of(s, self.edges)
        for k in np.unique(bins[bins >= 0]).tolist():
            m = bins == k
            self.seen[k] += int(m.sum())
            if self.per_bin == 0:
                continue
            p = np.concatenate([self._prio[k], prio[m]])
            keep = np.argsort(p, kind="stable")[: self.per_bin]
            self._prio[k] = p[keep]
            self._d1[k] = np.concatenate([self._d1[k], a[m]])[keep]
            self._d2[k] = np.concatenate([self._d2[k], b[m]])[keep]
            self._sim[k] = np.concatenate([self._sim[k], s[m]])[keep]

    def samples(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for k in range(len(self.edges) - 1):
            order = np.lexsort((self._d2[k], self._d1[k]))
            for i in order.tolist():
                out.append(
                    {
                        "bin_lo": self.edges[k],
                        "bin_hi": self.edges[k + 1],
                        "d1": int(self._d1[k][i]),
                        "d2": int(self._d2[k][i]),
                        "sim": float(self._sim[k][i]),
                    }
                )
        return out

    def bin_counts(self) -> list[dict[str, Any]]:
        return [
            {
                "bin_lo": self.edges[k],
                "bin_hi": self.edges[k + 1],
                "candidates": self.seen[k],
                "sampled": len(self._d1[k]),
            }
            for k in range(len(self.edges) - 1)
        ]


def attach_texts(
    samples: Iterable[dict[str, Any]], texts: TextSource, max_chars: int | None = None
) -> list[dict[str, Any]]:
    """Add ``text1``/``text2`` (optionally truncated) so a judge can read each sampled pair."""
    out = []
    for rec in samples:
        t1, t2 = texts[int(rec["d1"])], texts[int(rec["d2"])]
        if max_chars is not None:
            t1, t2 = t1[:max_chars], t2[:max_chars]
        out.append({**rec, "text1": t1, "text2": t2})
    return out


def rates_by_bin(records: Iterable[Mapping[str, Any]], flag: str) -> list[dict[str, Any]]:
    """Per-bin ``n``, ``n_flagged`` and ``rate`` of a boolean field (e.g. a judge's ``duplicate``)."""
    acc: dict[tuple[float, float], list[int]] = {}
    for rec in records:
        if rec.get(flag) is None:
            continue
        key = (float(rec["bin_lo"]), float(rec["bin_hi"]))
        cell = acc.setdefault(key, [0, 0])
        cell[0] += 1
        cell[1] += int(bool(rec[flag]))
    return [
        {"bin_lo": lo, "bin_hi": hi, "n": n, "n_flagged": f, "rate": f / n if n else None}
        for (lo, hi), (n, f) in sorted(acc.items())
    ]


def write_bin_samples(
    path: str | Path, sampler: BinSampler, cfg: AnalysisConfig, texts: TextSource | None = None
) -> int:
    samples = sampler.samples()
    if cfg.include_text and texts is not None:
        samples = attach_texts(samples, texts, cfg.max_chars)
    return write_jsonl(path, samples)
