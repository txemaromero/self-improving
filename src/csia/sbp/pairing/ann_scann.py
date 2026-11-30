"""ScaNN index over one value shard: the thesis backend (App. B.1.1, L4894-4898), optional here.

ScaNN is Linux-only (``pip install 'csia[ann]'``) and is not installed on the development machine, so this
module is imported lazily and raises a clear error without it. Same API as
:class:`csia.sbp.pairing.ann_faiss.FaissIndex`.

Mapping of the thesis description onto the ScaNN builder (``scann_ops_pybind.builder``, google-research
``scann/scann_ops/py/scann_builder.py``):

* "ScaNN search tree with sqrt(N) leaves" -> ``.tree(num_leaves=ceil(sqrt(N)), num_leaves_to_search=...)``;
* "8-bit quantization" -> ``.score_brute_force(quantize=True)``, i.e. int8 fixed-point scoring
  (``ReorderType.INT8``) inside the searched leaves. The thesis does not say which ScaNN stage was
  quantised; this is our reading. ``quantization="none"`` scores in float32. PQ/AH and HNSW are not offered.
* inner-product similarity (§3.3.2, L2206) -> distance measure ``"dot_product"``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from csia.sbp.pairing.ann_faiss import META, FloatArray, IntArray, pad_results
from csia.sbp.pairing.config import AnnConfig


def import_scann() -> Any:
    try:
        import scann  # type: ignore[import-not-found,unused-ignore]
    except ImportError as exc:
        raise ImportError(
            "ann.backend='scann' needs ScaNN, which is Linux-only (pip install 'csia[ann]'). "
            "Use ann.backend='faiss' (index='ivf', quantization='sq8' mirrors the thesis tree and 8-bit "
            "quantisation)."
        ) from exc
    return scann


class ScannIndex:
    backend = "scann"

    def __init__(self, searcher: Any, *, size: int, dim: int, nprobe: int | None, cfg: AnnConfig) -> None:
        self._searcher = searcher
        self.size = size
        self.dim = dim
        self.nprobe = nprobe
        self._cfg = cfg
        if cfg.threads is not None:
            searcher.set_num_threads(cfg.threads)

    @property
    def factory(self) -> str:
        tree = f"tree{self._cfg.leaves(self.size)}," if self._cfg.index == "ivf" else ""
        return f"scann:{tree}bf-{'int8' if self._cfg.quantization == 'sq8' else 'float32'}"

    @classmethod
    def build(cls, vectors: npt.ArrayLike, cfg: AnnConfig) -> ScannIndex:
        scann = import_scann()
        if cfg.index == "hnsw" or cfg.quantization == "pq":
            raise ValueError("the ScaNN backend supports index flat|ivf and quantization none|sq8")
        x = np.ascontiguousarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("need a non-empty 2-D matrix of unit-norm vectors")
        n, dim = (int(s) for s in x.shape)
        builder = scann.scann_ops_pybind.builder(x, min(cfg.top_k + 1, n), "dot_product")
        nprobe: int | None = None
        if cfg.index == "ivf":
            leaves = cfg.leaves(n)
            nprobe = cfg.probes(leaves)
            builder = builder.tree(
                num_leaves=leaves,
                num_leaves_to_search=nprobe,
                training_sample_size=min(n, cfg.train_sample_size),
            )
        builder = builder.score_brute_force(quantize=cfg.quantization == "sq8")
        return cls(builder.build(), size=n, dim=dim, nprobe=nprobe, cfg=cfg)

    def search(self, queries: npt.ArrayLike, k: int) -> tuple[IntArray, FloatArray]:
        q = np.ascontiguousarray(queries, dtype=np.float32)
        kk = min(k, self.size)
        out_i: list[IntArray] = []
        out_s: list[FloatArray] = []
        for start in range(0, q.shape[0], self._cfg.search_batch_size):
            ids, scores = self._searcher.search_batched(
                q[start : start + self._cfg.search_batch_size],
                final_num_neighbors=kk,
                leaves_to_search=self.nprobe,
            )
            i, s = pad_results(ids, scores, k)
            out_i.append(i)
            out_s.append(s)
        if not out_i:
            return np.zeros((0, k), dtype=np.int64), np.zeros((0, k), dtype=np.float32)
        return np.concatenate(out_i), np.concatenate(out_s)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self._searcher.serialize(str(d))
        meta = {"backend": self.backend, "factory": self.factory, "size": self.size, "dim": self.dim}
        meta["nprobe"] = self.nprobe
        (d / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, cfg: AnnConfig) -> ScannIndex:
        scann = import_scann()
        d = Path(directory)
        meta = json.loads((d / META).read_text(encoding="utf-8"))
        searcher = scann.scann_ops_pybind.load_searcher(str(d))
        return cls(searcher, size=int(meta["size"]), dim=int(meta["dim"]), nprobe=meta.get("nprobe"), cfg=cfg)
