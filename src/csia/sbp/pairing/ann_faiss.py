"""FAISS index over one value shard (default ANN backend; DECISIONS D-SBP-10).

The thesis uses ScaNN "with 8-bit quantization" and a search tree with sqrt(N) leaves per value shard
(App. B.1.1, L4894-4898). The FAISS counterparts, all with inner-product similarity (§3.3.2, L2206):

=========  ============  ===============================================================
index      quantization  FAISS factory string
=========  ============  ===============================================================
flat       none          ``Flat`` (exact; used by tests and ``smoke``)
flat       sq8 / pq      ``SQ8`` / ``PQ{m}x{nbits}``
ivf        none          ``IVF{nlist},Flat``, nlist = ceil(sqrt(N)) "leaves" (L4897-4898)
ivf        sq8           ``IVF{nlist},SQ8``: tree + 8-bit scalar quantisation, closest to the thesis
ivf        pq            ``IVF{nlist},PQ{m}x{nbits}``
hnsw       none / sq8    ``HNSW{M}`` / ``HNSW{M},SQ8`` (graph index; not in the thesis)
=========  ============  ===============================================================
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from csia.sbp.pairing.config import AnnConfig

log = logging.getLogger(__name__)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]

META = "meta.json"


def pad_results(indices: Any, scores: Any, k: int) -> tuple[IntArray, FloatArray]:
    """int64 ids / float32 scores of shape ``(n, k)``; missing results become ``-1`` / ``-inf``."""
    idx = np.asarray(indices, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float32)
    if idx.ndim == 1:
        idx, sc = idx[None, :], sc[None, :]
    n, have = idx.shape
    if have < k:
        idx = np.concatenate([idx, np.full((n, k - have), -1, dtype=np.int64)], axis=1)
        sc = np.concatenate([sc, np.full((n, k - have), -np.inf, dtype=np.float32)], axis=1)
    idx, sc = idx[:, :k].copy(), sc[:, :k].copy()
    sc[idx < 0] = -np.inf
    return idx, sc


def factory_string(cfg: AnnConfig, n: int, dim: int) -> str:
    if cfg.quantization == "pq":
        if dim % cfg.pq_m:
            raise ValueError(f"pq_m={cfg.pq_m} must divide the embedding dimension {dim}")
        codec = f"PQ{cfg.pq_m}x{cfg.pq_nbits}"
    else:
        codec = {"none": "Flat", "sq8": "SQ8"}[cfg.quantization]
    if cfg.index == "flat":
        return codec
    if cfg.index == "ivf":
        return f"IVF{cfg.leaves(n)},{codec}"
    if cfg.quantization == "pq":
        raise ValueError("index=hnsw supports quantization none or sq8")
    return f"HNSW{cfg.hnsw_m}" if cfg.quantization == "none" else f"HNSW{cfg.hnsw_m},SQ8"


class FaissIndex:
    """A trained FAISS index over the vectors of one value shard (local ids ``0..size-1``)."""

    backend = "faiss"

    def __init__(self, index: Any, *, size: int, dim: int, factory: str, nprobe: int | None, cfg: AnnConfig):
        self._index = index
        self.size = size
        self.dim = dim
        self.factory = factory
        self.nprobe = nprobe
        self._cfg = cfg
        self._set_search_params()

    def _set_search_params(self) -> None:
        import faiss

        if self._cfg.threads is not None:
            faiss.omp_set_num_threads(self._cfg.threads)
        params = faiss.ParameterSpace()
        if self.nprobe is not None:
            params.set_index_parameter(self._index, "nprobe", self.nprobe)
        if self._cfg.index == "hnsw":
            params.set_index_parameter(self._index, "efSearch", self._cfg.hnsw_ef_search)

    @classmethod
    def build(cls, vectors: npt.ArrayLike, cfg: AnnConfig) -> FaissIndex:
        import faiss

        x = np.ascontiguousarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("need a non-empty 2-D matrix of unit-norm vectors")
        n, dim = (int(s) for s in x.shape)
        factory = factory_string(cfg, n, dim)
        if cfg.threads is not None:
            faiss.omp_set_num_threads(cfg.threads)
        index = faiss.index_factory(dim, factory, faiss.METRIC_INNER_PRODUCT)
        if not index.is_trained:
            if n > cfg.train_sample_size:
                rng = np.random.default_rng(cfg.seed)
                sample = x[np.sort(rng.choice(n, size=cfg.train_sample_size, replace=False))]
            else:
                sample = x
            if cfg.quantization == "pq" and sample.shape[0] < 2**cfg.pq_nbits:
                raise ValueError(
                    f"PQ with {cfg.pq_nbits} bits needs >= {2**cfg.pq_nbits} training vectors, got "
                    f"{sample.shape[0]}; lower ann.pq_nbits or use quantization=sq8"
                )
            index.train(np.ascontiguousarray(sample))
        index.add(x)
        nprobe = cfg.probes(cfg.leaves(n)) if cfg.index == "ivf" else None
        log.info("faiss %s over %d vectors (dim %d, nprobe %s)", factory, n, dim, nprobe)
        return cls(index, size=n, dim=dim, factory=factory, nprobe=nprobe, cfg=cfg)

    def search(self, queries: npt.ArrayLike, k: int) -> tuple[IntArray, FloatArray]:
        """Top-``k`` local ids and inner products per query, best first."""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (n, {self.dim})")
        kk = min(k, self.size)
        out_i: list[IntArray] = []
        out_s: list[FloatArray] = []
        bs = self._cfg.search_batch_size
        for start in range(0, q.shape[0], bs):
            scores, ids = self._index.search(q[start : start + bs], kk)
            i, s = pad_results(ids, scores, k)
            out_i.append(i)
            out_s.append(s)
        if not out_i:
            return np.zeros((0, k), dtype=np.int64), np.zeros((0, k), dtype=np.float32)
        return np.concatenate(out_i), np.concatenate(out_s)

    def save(self, directory: str | Path) -> None:
        import faiss

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(d / "index.faiss"))
        meta = {"backend": self.backend, "factory": self.factory, "size": self.size, "dim": self.dim}
        meta["nprobe"] = self.nprobe
        (d / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, cfg: AnnConfig) -> FaissIndex:
        import faiss

        d = Path(directory)
        meta = json.loads((d / META).read_text(encoding="utf-8"))
        index = faiss.read_index(str(d / "index.faiss"))
        return cls(
            index,
            size=int(meta["size"]),
            dim=int(meta["dim"]),
            factory=str(meta["factory"]),
            nprobe=meta.get("nprobe"),
            cfg=cfg,
        )
