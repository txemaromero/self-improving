"""Token packing into memory-mapped ``.bin`` files with a document index.

Layout of a packed dataset directory::

    tokens.bin     flat token stream (uint16 if vocab <= 65535, else uint32)
    doc_index.npy  int64 array of length n_docs + 1: document i is tokens[idx[i]:idx[i+1]]
    meta.json      {"dtype", "vocab_size", "n_docs", "n_tokens", "eos_id"}

Keeping document boundaries (not just a flat stream) is what lets SBP's compute-matched mixtures
count tokens exactly and guarantee that synthetic documents are never repeated
(docs/ARCHITECTURE.md §3.4).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

TOKENS = "tokens.bin"
INDEX = "doc_index.npy"
META = "meta.json"


def dtype_for_vocab(vocab_size: int) -> np.dtype[Any]:
    return np.dtype(np.uint16) if vocab_size <= np.iinfo(np.uint16).max + 1 else np.dtype(np.uint32)


@dataclass(frozen=True)
class PackStats:
    n_docs: int
    n_tokens: int
    dtype: str


def pack_documents(
    docs: Iterable[Sequence[int]],
    out_dir: str | Path,
    *,
    vocab_size: int,
    eos_id: int | None = None,
    buffer_tokens: int = 1 << 20,
) -> PackStats:
    """Append each document's token ids (plus ``eos_id`` if given) to ``tokens.bin``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = dtype_for_vocab(vocab_size)
    max_id = int(np.iinfo(dtype).max)
    offsets = [0]
    buffer: list[int] = []
    total = 0
    with (out / TOKENS).open("wb") as fh:
        for doc in docs:
            ids = list(doc)
            if eos_id is not None:
                ids.append(eos_id)
            if ids and (min(ids) < 0 or max(ids) > max_id or max(ids) >= vocab_size):
                raise ValueError(f"token id out of range for vocab_size={vocab_size}")
            buffer.extend(ids)
            total += len(ids)
            offsets.append(total)
            if len(buffer) >= buffer_tokens:
                np.asarray(buffer, dtype=dtype).tofile(fh)
                buffer.clear()
        if buffer:
            np.asarray(buffer, dtype=dtype).tofile(fh)
    np.save(out / INDEX, np.asarray(offsets, dtype=np.int64))
    meta = {
        "dtype": dtype.name,
        "vocab_size": vocab_size,
        "n_docs": len(offsets) - 1,
        "n_tokens": total,
        "eos_id": eos_id,
    }
    (out / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return PackStats(meta["n_docs"], total, dtype.name)  # type: ignore[arg-type]


class PackedDataset:
    """Read-only view over a packed directory (memory-mapped; cheap to open)."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.meta: dict[str, Any] = json.loads((self.dir / META).read_text(encoding="utf-8"))
        self.dtype = np.dtype(self.meta["dtype"])
        n = int(self.meta["n_tokens"])
        self.tokens: npt.NDArray[Any] = (
            np.memmap(self.dir / TOKENS, dtype=self.dtype, mode="r", shape=(n,))
            if n > 0
            else np.zeros(0, dtype=self.dtype)
        )
        self.index: npt.NDArray[np.int64] = np.load(self.dir / INDEX)

    @property
    def n_docs(self) -> int:
        return int(self.meta["n_docs"])

    @property
    def n_tokens(self) -> int:
        return int(self.meta["n_tokens"])

    @property
    def vocab_size(self) -> int:
        return int(self.meta["vocab_size"])

    def doc(self, i: int) -> npt.NDArray[np.int64]:
        start, end = int(self.index[i]), int(self.index[i + 1])
        return np.asarray(self.tokens[start:end], dtype=np.int64)

    def doc_lengths(self) -> npt.NDArray[np.int64]:
        return np.diff(self.index)

    def num_blocks(self, block_size: int) -> int:
        return self.n_tokens // block_size

    def block(self, j: int, block_size: int) -> npt.NDArray[np.int64]:
        """The j-th non-overlapping block of the flat stream (documents concatenated)."""
        start = j * block_size
        return np.asarray(self.tokens[start : start + block_size], dtype=np.int64)

    def iter_docs(self) -> Iterator[npt.NDArray[np.int64]]:
        for i in range(self.n_docs):
            yield self.doc(i)
