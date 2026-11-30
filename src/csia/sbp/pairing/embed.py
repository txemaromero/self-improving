"""Corpus access and chunked, resumable document embedding (App. B.1.1, L4893-4894).

Corpus convention (shared with the rest of SBP): a sharded JSONL directory written by
:class:`csia.core.data.ShardedJsonlWriter`, one record ``{"id": int, "text": str}`` per document, ids dense
``0..N-1`` and stored in id order. Row ``i`` of the embedding matrix is document ``i``.

Embedding layout::

    embeddings/state.json        embedder name, dim, dtype, chunk size, n_docs (guards against mixing runs)
    embeddings/part-00000.npy    rows [0, chunk_size)        (float32 or float16, unit-norm rows)
    embeddings/part-00001.npy    rows [chunk_size, 2 chunk_size)
    embeddings/manifest.json     id range of every part; written last

Each part is written atomically, so a rerun skips the parts that exist and embeds only the missing ones.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np

from csia.core.data import Manifest, read_sharded_jsonl
from csia.core.embed import Embedder, FloatArray, l2_normalize
from csia.sbp.pairing.config import EmbeddingConfig

log = logging.getLogger(__name__)

EMBEDDINGS_DIR = "embeddings"
_STATE = "state.json"
_MANIFEST = "manifest.json"


# --------------------------------------------------------------------------- corpus access
def corpus_size(corpus_dir: str | Path) -> int:
    return Manifest.load(corpus_dir).records


def iter_corpus(corpus_dir: str | Path, *, verify: bool = True) -> Iterator[tuple[int, str]]:
    """``(id, text)`` in id order; raises if ids are not dense and ordered (the convention above)."""
    for position, rec in enumerate(read_sharded_jsonl(corpus_dir, verify=verify)):
        doc_id = rec.get("id")
        if doc_id != position:
            raise ValueError(
                f"{corpus_dir}: record {position} has id {doc_id!r}; D_pretrain ids must be dense 0..N-1 "
                "and stored in order"
            )
        text = rec.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{corpus_dir}: document {doc_id} has no string 'text'")
        yield position, text


class CorpusTexts:
    """Random access to document texts by id.

    Small or compressed corpora are held in memory; larger uncompressed ones are indexed by byte offset
    (one pass over the shards) and read with seeks, so dedup can fetch any ``d2`` without loading the corpus.
    """

    def __init__(
        self, corpus_dir: str | Path, *, in_memory: bool | None = None, max_in_memory: int = 200_000
    ) -> None:
        self.dir = Path(corpus_dir)
        manifest = Manifest.load(self.dir)
        compressed = any(s.name.endswith(".gz") for s in manifest.shards)
        if in_memory is None:
            in_memory = compressed or manifest.records <= max_in_memory
        if not in_memory and compressed:
            raise ValueError("offset indexing needs uncompressed shards")
        self._n = manifest.records
        self._texts: list[str] | None = None
        self._shard_names = [s.name for s in manifest.shards]
        self._handles: dict[int, IO[bytes]] = {}
        if in_memory:
            self._texts = [t for _, t in iter_corpus(self.dir)]
            return
        shard_of = np.empty(self._n, dtype=np.int32)
        offset_of = np.empty(self._n, dtype=np.int64)
        i = 0
        for s, name in enumerate(self._shard_names):
            with (self.dir / name).open("rb") as fh:
                while True:
                    pos = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    if line.strip():
                        if i >= self._n:
                            raise ValueError(f"{self.dir}: more records than the manifest lists")
                        shard_of[i], offset_of[i] = s, pos
                        i += 1
        if i != self._n:
            raise ValueError(f"{self.dir}: manifest lists {self._n} records, found {i}")
        self._shard_of, self._offset_of = shard_of, offset_of

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, doc_id: int) -> str:
        if not 0 <= doc_id < self._n:
            raise IndexError(doc_id)
        if self._texts is not None:
            return self._texts[doc_id]
        s = int(self._shard_of[doc_id])
        fh = self._handles.get(s)
        if fh is None:
            fh = self._handles[s] = (self.dir / self._shard_names[s]).open("rb")
        fh.seek(int(self._offset_of[doc_id]))
        rec = json.loads(fh.readline())
        if rec.get("id") != doc_id:
            raise ValueError(f"{self.dir}: offset index points to id {rec.get('id')} for {doc_id}")
        return str(rec["text"])

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()

    def __enter__(self) -> CorpusTexts:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- embedding store
@dataclass(frozen=True)
class EmbeddingPart:
    name: str
    start: int
    end: int


@dataclass
class EmbeddingManifest:
    n_docs: int
    dim: int
    dtype: str
    embedder: str
    chunk_size: int
    parts: list[EmbeddingPart] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["parts"] = [asdict(p) for p in self.parts]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EmbeddingManifest:
        parts = [EmbeddingPart(**p) for p in d.get("parts", [])]
        return cls(
            n_docs=int(d["n_docs"]),
            dim=int(d["dim"]),
            dtype=str(d["dtype"]),
            embedder=str(d["embedder"]),
            chunk_size=int(d["chunk_size"]),
            parts=parts,
        )

    @classmethod
    def load(cls, directory: str | Path) -> EmbeddingManifest:
        path = Path(directory) / _MANIFEST
        if not path.exists():
            raise FileNotFoundError(f"no {_MANIFEST} in {directory}: run embed_corpus first")
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))


def _part_name(index: int) -> str:
    return f"part-{index:05d}.npy"


def _save_npy_atomic(path: Path, array: np.ndarray[Any, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as fh:
        np.save(fh, array)
    tmp.replace(path)


def _part_is_complete(path: Path, rows: int, dim: int, dtype: str) -> bool:
    if not path.exists():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        ok = arr.shape == (rows, dim) and arr.dtype == np.dtype(dtype)
        del arr
        return bool(ok)
    except (OSError, ValueError):
        return False


def embed_corpus(
    corpus_dir: str | Path, out_dir: str | Path, embedder: Embedder, cfg: EmbeddingConfig | None = None
) -> EmbeddingManifest:
    """Embed every document of ``corpus_dir`` into ``out_dir/part-*.npy``; resumable at part granularity."""
    cfg = cfg or EmbeddingConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = corpus_size(corpus_dir)
    if n == 0:
        raise ValueError(f"{corpus_dir} is empty")
    state = {
        "embedder": embedder.name,
        "dim": int(embedder.dim),
        "dtype": cfg.dtype,
        "chunk_size": cfg.chunk_size,
        "n_docs": n,
    }
    state_path = out / _STATE
    if state_path.exists():
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        if previous != state:
            raise ValueError(
                f"{out} holds embeddings made with {previous}, not {state}; use a fresh directory"
            )
    else:
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    manifest_path = out / _MANIFEST
    if manifest_path.exists():
        done = EmbeddingManifest.load(out)
        if all(_part_is_complete(out / p.name, p.end - p.start, done.dim, done.dtype) for p in done.parts):
            return done
        manifest_path.unlink()

    chunk = cfg.chunk_size
    n_parts = -(-n // chunk)
    parts = [EmbeddingPart(_part_name(i), i * chunk, min(n, (i + 1) * chunk)) for i in range(n_parts)]
    todo = {
        i
        for i, p in enumerate(parts)
        if not _part_is_complete(out / p.name, p.end - p.start, embedder.dim, cfg.dtype)
    }
    log.info("embedding %d documents: %d/%d parts to do (%s)", n, len(todo), n_parts, embedder.name)
    if todo:
        buffer: list[str] = []
        for doc_id, text in iter_corpus(corpus_dir):
            part = doc_id // chunk
            if part in todo:
                buffer.append(text)
                if doc_id == parts[part].end - 1:
                    _write_part(out / parts[part].name, embedder, buffer, cfg.dtype)
                    log.info("embedded part %d/%d", part + 1, n_parts)
                    buffer = []
                    todo.discard(part)
                    if not todo:
                        break
    manifest = EmbeddingManifest(n, int(embedder.dim), cfg.dtype, embedder.name, chunk, parts)
    manifest_path.write_text(json.dumps(manifest.to_json(), indent=2), encoding="utf-8")
    return manifest


def _write_part(path: Path, embedder: Embedder, texts: Sequence[str], dtype: str) -> None:
    vectors = np.asarray(embedder.embed(texts), dtype=np.float32)
    if vectors.shape != (len(texts), embedder.dim):
        raise ValueError(f"embedder returned shape {vectors.shape}, expected {(len(texts), embedder.dim)}")
    _save_npy_atomic(path, l2_normalize(vectors).astype(dtype))


class EmbeddingStore:
    """Read rows ``[start, end)`` of the embedding matrix as float32 (memory-mapped parts)."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.manifest = EmbeddingManifest.load(self.dir)

    @property
    def n_docs(self) -> int:
        return self.manifest.n_docs

    @property
    def dim(self) -> int:
        return self.manifest.dim

    def load_range(self, start: int, end: int) -> FloatArray:
        if not 0 <= start <= end <= self.n_docs:
            raise IndexError(f"range [{start}, {end}) outside [0, {self.n_docs})")
        pieces: list[FloatArray] = []
        for p in self.manifest.parts:
            lo, hi = max(start, p.start), min(end, p.end)
            if lo >= hi:
                continue
            mm = np.load(self.dir / p.name, mmap_mode="r")
            pieces.append(np.array(mm[lo - p.start : hi - p.start], dtype=np.float32))
            del mm  # release the mapping (Windows keeps mapped files locked)
        if not pieces:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.ascontiguousarray(np.concatenate(pieces, axis=0))
        # float16 storage moves norms by ~1e-3; re-project onto the unit sphere (§3.3.2, L2205).
        return l2_normalize(out) if self.manifest.dtype != "float32" else out
