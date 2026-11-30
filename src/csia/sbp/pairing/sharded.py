"""Distributed top-k neighbour search of Fig. B.1 as independent jobs (App. B.1.1, L4894-4902).

Thesis design (Fig. B.1, transcribed in docs/verification/sbp.md §c):

1. **Asymmetric sharding.** D_pretrain is split twice: into 1,024 *key* shards (the queries) and into 32
   *value* shards (the database).
2. **One search tree per value shard** with sqrt(N) leaves, N = vectors in that value shard, 8-bit quantised.
3. **Salting.** The searcher of a value shard is copied, one copy per key shard ("we create multiple copies
   of the ScaNN searcher and assign one key shard to each salted copy"), and each copy is one worker of the
   distributed search.
4. **Aggregation by key.** Every key gathers its candidates from the 32 value shards and keeps the top 200.

Here each (key shard, value shard) pair is one job, :func:`search_shard`, which loads its *own* copy of the
value shard's serialised searcher from ``ann/index/vNNNNN/``; that per-job copy is the salted searcher.
Jobs run as ``python -m csia.sbp.pairing.sharded --work-dir W --key-shard i --value-shard j --config C``
through :mod:`csia.core.jobs` (local subprocesses, Slurm or Kubernetes), or all in this process with
:func:`run_local`, which builds each value index once and reuses it, read-only, for every key shard in
turn. Sharing one in-memory copy gives the same results as separate salted copies, because a search never
modifies the searcher.

Layout under ``work_dir`` (``embeddings/`` comes from :func:`csia.sbp.pairing.embed.embed_corpus`)::

    ann/plan.json                    shard id ranges + hash of the result-determining config
    ann/config.json                  AnnConfig, passed to the job processes
    ann/index/v00000/                serialised searcher of value shard 0 (+ meta.json)
    ann/partial/k00000-v00000.npz    top-k of key shard 0 within value shard 0 (global ids, scores)
    ann/topk/k00000.npz              global top-k of key shard 0 after aggregation

Every file is written atomically and skipped when present, so any step can be rerun after a failure.
Shards are contiguous id ranges (the thesis does not say how documents were assigned to shards).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from csia.core.jobs import Job, JobResult, JobRunner, JobStatus, Resources
from csia.core.repro import stable_hash
from csia.sbp.pairing.config import AnnConfig
from csia.sbp.pairing.embed import EMBEDDINGS_DIR, EmbeddingStore

log = logging.getLogger(__name__)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float32]

ANN_DIR = "ann"


class AnnIndex(Protocol):
    size: int
    dim: int

    @property
    def factory(self) -> str: ...

    def search(self, queries: npt.ArrayLike, k: int) -> tuple[IntArray, FloatArray]: ...

    def save(self, directory: str | Path) -> None: ...


def build_index(vectors: npt.ArrayLike, cfg: AnnConfig) -> AnnIndex:
    if cfg.backend == "scann":
        from csia.sbp.pairing.ann_scann import ScannIndex

        return ScannIndex.build(vectors, cfg)
    from csia.sbp.pairing.ann_faiss import FaissIndex

    return FaissIndex.build(vectors, cfg)


def load_index(directory: str | Path, cfg: AnnConfig) -> AnnIndex:
    if cfg.backend == "scann":
        from csia.sbp.pairing.ann_scann import ScannIndex

        return ScannIndex.load(directory, cfg)
    from csia.sbp.pairing.ann_faiss import FaissIndex

    return FaissIndex.load(directory, cfg)


# --------------------------------------------------------------------------- plan
Range = tuple[int, int]


def _split(n: int, parts: int) -> tuple[Range, ...]:
    """``parts`` contiguous ranges covering ``[0, n)``; sizes differ by at most one."""
    base, extra = divmod(n, parts)
    out: list[Range] = []
    start = 0
    for i in range(parts):
        end = start + base + (1 if i < extra else 0)
        out.append((start, end))
        start = end
    return tuple(out)


@dataclass(frozen=True)
class ShardPlan:
    n_docs: int
    key_ranges: tuple[Range, ...]
    value_ranges: tuple[Range, ...]

    @property
    def n_key_shards(self) -> int:
        return len(self.key_ranges)

    @property
    def n_value_shards(self) -> int:
        return len(self.value_ranges)

    def to_json(self) -> dict[str, Any]:
        return {
            "n_docs": self.n_docs,
            "key_ranges": [list(r) for r in self.key_ranges],
            "value_ranges": [list(r) for r in self.value_ranges],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ShardPlan:
        return cls(
            int(d["n_docs"]),
            tuple((int(a), int(b)) for a, b in d["key_ranges"]),
            tuple((int(a), int(b)) for a, b in d["value_ranges"]),
        )


def plan(n_docs: int, key_shards: int, value_shards: int) -> ShardPlan:
    """Contiguous key and value shards (Fig. B.1: 1,024 and 32); counts are clamped to ``n_docs``."""
    if n_docs <= 0 or key_shards <= 0 or value_shards <= 0:
        raise ValueError("n_docs and shard counts must be positive")
    return ShardPlan(
        n_docs, _split(n_docs, min(key_shards, n_docs)), _split(n_docs, min(value_shards, n_docs))
    )


def _ann(work_dir: str | Path) -> Path:
    return Path(work_dir) / ANN_DIR


def index_dir(work_dir: str | Path, value_shard: int) -> Path:
    return _ann(work_dir) / "index" / f"v{value_shard:05d}"


def partial_path(work_dir: str | Path, key_shard: int, value_shard: int) -> Path:
    return _ann(work_dir) / "partial" / f"k{key_shard:05d}-v{value_shard:05d}.npz"


def topk_path(work_dir: str | Path, key_shard: int) -> Path:
    return _ann(work_dir) / "topk" / f"k{key_shard:05d}.npz"


def config_path(work_dir: str | Path) -> Path:
    return _ann(work_dir) / "config.json"


def _store(work_dir: str | Path) -> EmbeddingStore:
    return EmbeddingStore(Path(work_dir) / EMBEDDINGS_DIR)


def prepare(work_dir: str | Path, cfg: AnnConfig) -> ShardPlan:
    """Write (or check) ``ann/plan.json`` and ``ann/config.json``; returns the plan."""
    ann = _ann(work_dir)
    ann.mkdir(parents=True, exist_ok=True)
    p = plan(_store(work_dir).n_docs, cfg.key_shards, cfg.value_shards)
    record = {"plan": p.to_json(), "config_hash": stable_hash(cfg.result_fields())}
    path = ann / "plan.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != record:
            raise ValueError(
                f"{path} was made with a different plan or ANN config; delete {ann} to search again"
            )
    else:
        _write_text_atomic(path, json.dumps(record, indent=2))
    if not config_path(work_dir).exists():
        _write_text_atomic(config_path(work_dir), cfg.model_dump_json(indent=2))
    return p


def load_plan(work_dir: str | Path) -> ShardPlan:
    return ShardPlan.from_json(json.loads((_ann(work_dir) / "plan.json").read_text(encoding="utf-8"))["plan"])


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _save_npz_atomic(path: Path, indices: IntArray, scores: FloatArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as fh:
        np.savez(fh, indices=indices, scores=scores)
    tmp.replace(path)


def load_npz(path: str | Path) -> tuple[IntArray, FloatArray]:
    with np.load(path) as z:
        return np.asarray(z["indices"], dtype=np.int64), np.asarray(z["scores"], dtype=np.float32)


# --------------------------------------------------------------------------- top-k merging
def merge_topk(indices: npt.ArrayLike, scores: npt.ArrayLike, k: int) -> tuple[IntArray, FloatArray]:
    """Row-wise top-``k`` by score (ties: smaller id first); ``-1`` / ``-inf`` entries sort last and pad."""
    idx = np.asarray(indices, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float32).copy()
    sc[idx < 0] = -np.inf
    order = np.lexsort((np.where(idx < 0, np.iinfo(np.int64).max, idx), -sc), axis=-1)
    idx = np.take_along_axis(idx, order, axis=1)[:, :k]
    sc = np.take_along_axis(sc, order, axis=1)[:, :k]
    if idx.shape[1] < k:
        n = idx.shape[0]
        idx = np.concatenate([idx, np.full((n, k - idx.shape[1]), -1, dtype=np.int64)], axis=1)
        sc = np.concatenate([sc, np.full((n, k - sc.shape[1]), -np.inf, dtype=np.float32)], axis=1)
    idx = np.where(np.isneginf(sc), -1, idx)
    return np.ascontiguousarray(idx), np.ascontiguousarray(sc)


# --------------------------------------------------------------------------- jobs
def build_value_index(work_dir: str | Path, value_shard: int, cfg: AnnConfig) -> Path:
    """Build and serialise the searcher of one value shard (idempotent; concurrent builders are safe)."""
    p = prepare(work_dir, cfg)
    out = index_dir(work_dir, value_shard)
    if (out / "meta.json").exists():
        return out
    start, end = p.value_ranges[value_shard]
    index = build_index(_store(work_dir).load_range(start, end), cfg)
    tmp = out.with_name(f"{out.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    index.save(tmp)
    try:
        tmp.replace(out)
    except OSError:  # another job finished the same (deterministic) index first
        shutil.rmtree(tmp, ignore_errors=True)
        if not (out / "meta.json").exists():
            raise
    return out


def search_shard(
    work_dir: str | Path, key_shard: int, value_shard: int, cfg: AnnConfig, *, index: AnnIndex | None = None
) -> Path:
    """Top-k of every key of ``key_shard`` among the vectors of ``value_shard`` -> ``ann/partial/...npz``.

    ``index`` lets an in-process caller reuse an already-loaded searcher; a job process loads its own copy
    (the salted searcher of Fig. B.1). Self-matches are removed when ``cfg.exclude_self``.
    """
    out = partial_path(work_dir, key_shard, value_shard)
    if out.exists():
        return out
    p = prepare(work_dir, cfg)
    ks, ke = p.key_ranges[key_shard]
    vs, ve = p.value_ranges[value_shard]
    if index is None:
        index = load_index(build_value_index(work_dir, value_shard, cfg), cfg)
    keys = _store(work_dir).load_range(ks, ke)
    overlap = cfg.exclude_self and ks < ve and vs < ke
    local, scores = index.search(keys, cfg.top_k + (1 if overlap else 0))
    ids = np.where(local >= 0, local + vs, -1)
    if overlap:
        is_self = ids == np.arange(ks, ke, dtype=np.int64)[:, None]
        ids[is_self] = -1
        scores[is_self] = -np.inf
    ids, scores = merge_topk(ids, scores, cfg.top_k)
    _save_npz_atomic(out, ids, scores)
    return out


def aggregate_key_shard(work_dir: str | Path, key_shard: int, cfg: AnnConfig) -> tuple[IntArray, FloatArray]:
    """Aggregation by key (Fig. B.1): merge the value-shard partials, keep the global top-k (default 200)."""
    out = topk_path(work_dir, key_shard)
    if out.exists():
        return load_npz(out)
    p = load_plan(work_dir)
    missing = [v for v in range(p.n_value_shards) if not partial_path(work_dir, key_shard, v).exists()]
    if missing:
        raise FileNotFoundError(f"key shard {key_shard}: missing partial results for value shards {missing}")
    ids: IntArray | None = None
    scores: FloatArray | None = None
    for v in range(p.n_value_shards):  # incremental merge keeps memory at O(keys * 2k)
        pi, ps = load_npz(partial_path(work_dir, key_shard, v))
        if ids is None or scores is None:
            ids, scores = merge_topk(pi, ps, cfg.top_k)
        else:
            ids, scores = merge_topk(np.concatenate([ids, pi], 1), np.concatenate([scores, ps], 1), cfg.top_k)
    assert ids is not None and scores is not None
    _save_npz_atomic(out, ids, scores)
    return ids, scores


def iter_topk(work_dir: str | Path, cfg: AnnConfig) -> Iterator[tuple[int, IntArray, FloatArray]]:
    """``(first key id, top-k ids, top-k scores)`` for every key shard, aggregating on demand."""
    p = load_plan(work_dir)
    for k, (start, _end) in enumerate(p.key_ranges):
        ids, scores = aggregate_key_shard(work_dir, k, cfg)
        yield start, ids, scores


def aggregate(work_dir: str | Path, cfg: AnnConfig) -> tuple[IntArray, FloatArray]:
    """Global ``(N, top_k)`` neighbour ids and scores, rows in document-id order."""
    parts = list(iter_topk(work_dir, cfg))
    return np.concatenate([i for _, i, _ in parts]), np.concatenate([s for _, _, s in parts])


def search_local(work_dir: str | Path, cfg: AnnConfig) -> ShardPlan:
    """Run every (key shard, value shard) search in this process, skipping finished partials."""
    p = prepare(work_dir, cfg)
    for v in range(p.n_value_shards):
        pending = [k for k in range(p.n_key_shards) if not partial_path(work_dir, k, v).exists()]
        if not pending:
            continue
        index = load_index(build_value_index(work_dir, v, cfg), cfg)  # one copy, shared read-only
        for k in pending:
            search_shard(work_dir, k, v, cfg, index=index)
        log.info("value shard %d/%d searched by %d key shards", v + 1, p.n_value_shards, len(pending))
    return p


def run_local(work_dir: str | Path, cfg: AnnConfig) -> tuple[IntArray, FloatArray]:
    """``smoke`` path: all shards in-process, then aggregation. Returns the global top-k matrices."""
    search_local(work_dir, cfg)
    return aggregate(work_dir, cfg)


def make_jobs(
    work_dir: str | Path,
    cfg: AnnConfig,
    *,
    python: str = sys.executable,
    resources: Resources | None = None,
) -> tuple[list[Job], list[Job]]:
    """``(index jobs, search jobs)``: one per value shard, then one per (key shard, value shard).

    Search jobs build a missing index themselves, so the second list is also valid on its own; running the
    index jobs first avoids building the same index in many workers.
    """
    wd = str(Path(work_dir).resolve())
    p = prepare(wd, cfg)
    _write_text_atomic(config_path(wd), cfg.model_dump_json(indent=2))  # current execution knobs for the jobs
    conf = str(config_path(wd))
    res = resources or Resources()
    base = (python, "-m", "csia.sbp.pairing.sharded", "--work-dir", wd, "--config", conf)
    builds = [
        Job(
            f"sbp-ann-index-v{v:05d}",
            (*base, "--build-index", "--value-shard", str(v)),
            workdir=wd,
            resources=res,
        )
        for v in range(p.n_value_shards)
    ]
    searches = [
        Job(
            f"sbp-ann-search-k{k:05d}-v{v:05d}",
            (*base, "--key-shard", str(k), "--value-shard", str(v)),
            workdir=wd,
            resources=res,
        )
        for k in range(p.n_key_shards)
        for v in range(p.n_value_shards)
    ]
    return builds, searches


def launch(
    work_dir: str | Path, cfg: AnnConfig, runner: JobRunner, *, resources: Resources | None = None
) -> list[JobResult]:
    """Run the index jobs, then the search jobs, with a runner that waits (e.g. ``LocalRunner``).

    Raises if a job fails. With a submitting runner (Slurm, Kubernetes) submit ``make_jobs`` yourself with
    the scheduler's dependencies, then call :func:`aggregate`.
    """
    builds, searches = make_jobs(work_dir, cfg, resources=resources)
    results: list[JobResult] = []
    for batch in (builds, searches):
        res = runner.run(batch)
        failed = [r for r in res if r.status != JobStatus.SUCCEEDED]
        if failed:
            details = ", ".join(f"{r.job_id} ({r.status.value}, log {r.log_path})" for r in failed)
            raise RuntimeError(f"ANN shard jobs did not succeed: {details}")
        results.extend(res)
    return results


# --------------------------------------------------------------------------- entry point
def _parse_config(value: str) -> AnnConfig:
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.exists() else value
    return AnnConfig.model_validate_json(text)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m csia.sbp.pairing.sharded", description="One job of the Fig. B.1 sharded top-k search."
    )
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--config", required=True, help="AnnConfig as JSON text or a path to a JSON file")
    ap.add_argument("--key-shard", type=int)
    ap.add_argument("--value-shard", type=int)
    ap.add_argument("--build-index", action="store_true", help="only build the index of --value-shard")
    ap.add_argument("--aggregate", action="store_true", help="aggregate --key-shard (or every key shard)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = _parse_config(args.config)
    if args.aggregate:
        p = load_plan(args.work_dir)
        shards = [args.key_shard] if args.key_shard is not None else list(range(p.n_key_shards))
        for k in shards:
            aggregate_key_shard(args.work_dir, k, cfg)
        print(f"aggregated {len(shards)} key shard(s)")
        return 0
    if args.value_shard is None:
        ap.error("--value-shard is required")
    if args.build_index:
        print(f"index ready: {build_value_index(args.work_dir, args.value_shard, cfg)}")
        return 0
    if args.key_shard is None:
        ap.error("--key-shard is required to search")
    print(f"partial written: {search_shard(args.work_dir, args.key_shard, args.value_shard, cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
