"""Sharded JSONL with a manifest.

Layout of a dataset directory::

    part-00000.jsonl[.gz]  part-00001.jsonl[.gz]  ...  manifest.json

``manifest.json`` lists each shard with its record count and sha256 so readers can verify integrity.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import IO, Any

MANIFEST = "manifest.json"


class ManifestError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_text(path: Path, mode: str) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")  # type: ignore[return-value]
    return path.open(mode, encoding="utf-8", newline="\n")


@dataclass
class ShardInfo:
    name: str
    records: int
    sha256: str


@dataclass
class Manifest:
    shards: list[ShardInfo] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def records(self) -> int:
        return sum(s.records for s in self.shards)

    def to_json(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "shards": [vars(s) for s in self.shards],
            "metadata": self.metadata,
        }

    @classmethod
    def load(cls, directory: str | Path) -> Manifest:
        path = Path(directory) / MANIFEST
        if not path.exists():
            raise ManifestError(f"missing {MANIFEST} in {directory}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([ShardInfo(**s) for s in data["shards"]], data.get("metadata", {}))


class ShardedJsonlWriter:
    """Write records to rotating shards; the manifest is written on :meth:`close`."""

    def __init__(
        self,
        directory: str | Path,
        *,
        records_per_shard: int = 100_000,
        compress: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        if (self.dir / MANIFEST).exists():
            raise ManifestError(f"{self.dir} already contains a finished dataset")
        self.records_per_shard = records_per_shard
        self.suffix = ".jsonl.gz" if compress else ".jsonl"
        self.manifest = Manifest(metadata=dict(metadata or {}))
        self._fh: IO[str] | None = None
        self._count = 0
        self._closed = False

    def _shard_path(self, index: int) -> Path:
        return self.dir / f"part-{index:05d}{self.suffix}"

    def _rotate(self) -> None:
        self._finish_shard()
        self._fh = _open_text(self._shard_path(len(self.manifest.shards)), "w")
        self._count = 0

    def _finish_shard(self) -> None:
        if self._fh is None:
            return
        self._fh.close()
        path = self._shard_path(len(self.manifest.shards))
        self.manifest.shards.append(ShardInfo(path.name, self._count, _sha256(path)))
        self._fh = None

    def write(self, record: dict[str, Any]) -> None:
        if self._closed:
            raise ManifestError("writer is closed")
        if self._fh is None or self._count >= self.records_per_shard:
            self._rotate()
        assert self._fh is not None
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._count += 1

    def write_many(self, records: Iterable[dict[str, Any]]) -> None:
        for r in records:
            self.write(r)

    def close(self) -> Manifest:
        if not self._closed:
            self._finish_shard()
            (self.dir / MANIFEST).write_text(
                json.dumps(self.manifest.to_json(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self._closed = True
        return self.manifest

    def __enter__(self) -> ShardedJsonlWriter:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if exc_type is None:
            self.close()
        elif self._fh is not None:
            self._fh.close()


def read_sharded_jsonl(directory: str | Path, *, verify: bool = True) -> Iterator[dict[str, Any]]:
    """Stream records from a sharded dataset, checking shard hashes and counts when ``verify``."""
    d = Path(directory)
    manifest = Manifest.load(d)
    for shard in manifest.shards:
        path = d / shard.name
        if verify and _sha256(path) != shard.sha256:
            raise ManifestError(f"checksum mismatch for {path}")
        n = 0
        with _open_text(path, "r") as fh:
            for line in fh:
                if line.strip():
                    n += 1
                    yield json.loads(line)
        if verify and n != shard.records:
            raise ManifestError(f"{path}: manifest says {shard.records} records, found {n}")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Single-file JSONL helper (small outputs: reports, trajectories)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open_text(p, "w") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with _open_text(Path(path), "r") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
