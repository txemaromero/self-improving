"""Uniform storage over local disk, S3 and GCS.

``Storage`` is rooted at a URI (``./artifacts``, ``file:///data``, ``s3://bucket/prefix``,
``gs://bucket/prefix``); all paths passed to its methods are relative to that root and use ``/``.
Remote backends go through ``fsspec`` (extras ``[cloud]`` provide ``s3fs``/``gcsfs``).
"""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import IO, Any


def _check_rel(path: str) -> str:
    p = PurePosixPath(path.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"storage paths must be relative and stay inside the root: {path!r}")
    return str(p)


class Storage(ABC):
    root: str

    @abstractmethod
    def put(self, local_path: str | Path, path: str) -> None: ...

    @abstractmethod
    def get(self, path: str, local_path: str | Path) -> Path: ...

    @abstractmethod
    def read_bytes(self, path: str) -> bytes: ...

    @abstractmethod
    def write_bytes(self, path: str, data: bytes) -> None: ...

    @abstractmethod
    def exists(self, path: str) -> bool: ...

    @abstractmethod
    def list(self, prefix: str = "") -> list[str]:
        """Relative paths of all files under ``prefix`` (recursive, sorted)."""

    @abstractmethod
    def delete(self, path: str) -> None: ...

    @abstractmethod
    def open(self, path: str, mode: str = "rb") -> IO[Any]: ...

    def read_text(self, path: str) -> str:
        return self.read_bytes(path).decode("utf-8")

    def write_text(self, path: str, text: str) -> None:
        self.write_bytes(path, text.encode("utf-8"))

    def uri(self, path: str) -> str:
        return f"{self.root.rstrip('/')}/{_check_rel(path)}"


class LocalStorage(Storage):
    def __init__(self, root: str | Path) -> None:
        root_str = str(root)
        if root_str.startswith("file://"):
            root_str = root_str[len("file://") :]
        self.base = Path(root_str).resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        self.root = str(self.base)

    def _p(self, path: str) -> Path:
        return self.base / _check_rel(path)

    def put(self, local_path: str | Path, path: str) -> None:
        dst = self._p(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, dst)

    def get(self, path: str, local_path: str | Path) -> Path:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._p(path), dst)
        return dst

    def read_bytes(self, path: str) -> bytes:
        return self._p(path).read_bytes()

    def write_bytes(self, path: str, data: bytes) -> None:
        dst = self._p(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # unique temp name: concurrent writers of the same path must not share (and truncate) one temp file
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(dst)  # atomic on the same filesystem
        finally:
            tmp.unlink(missing_ok=True)

    def exists(self, path: str) -> bool:
        return self._p(path).exists()

    def list(self, prefix: str = "") -> list[str]:
        start = self._p(prefix) if prefix else self.base
        if start.is_file():
            return [_check_rel(prefix)]
        if not start.exists():
            return []
        return sorted(p.relative_to(self.base).as_posix() for p in start.rglob("*") if p.is_file())

    def delete(self, path: str) -> None:
        p = self._p(path)
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()

    def open(self, path: str, mode: str = "rb") -> IO[Any]:
        p = self._p(path)
        if any(c in mode for c in "wa"):
            p.parent.mkdir(parents=True, exist_ok=True)
        return p.open(mode)


class FsspecStorage(Storage):
    """S3/GCS/any fsspec filesystem. Imported lazily so the base install needs no cloud SDKs."""

    def __init__(self, root: str, **storage_options: Any) -> None:
        import fsspec

        self.root = root.rstrip("/")
        self.fs: Any = fsspec.url_to_fs(self.root, **storage_options)[0]

    def _p(self, path: str) -> str:
        return f"{self.root}/{_check_rel(path)}"

    def put(self, local_path: str | Path, path: str) -> None:
        self.fs.put_file(str(local_path), self._p(path))

    def get(self, path: str, local_path: str | Path) -> Path:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        self.fs.get_file(self._p(path), str(local_path))
        return Path(local_path)

    def read_bytes(self, path: str) -> bytes:
        data: bytes = self.fs.cat_file(self._p(path))
        return data

    def write_bytes(self, path: str, data: bytes) -> None:
        self.fs.pipe_file(self._p(path), data)

    def exists(self, path: str) -> bool:
        return bool(self.fs.exists(self._p(path)))

    def list(self, prefix: str = "") -> list[str]:
        base = self._p(prefix) if prefix else self.root
        if not self.fs.exists(base):
            return []
        root_path = self.fs._strip_protocol(self.root)
        return sorted(f[len(root_path) :].lstrip("/") for f in self.fs.find(base) if not self.fs.isdir(f))

    def delete(self, path: str) -> None:
        if self.fs.exists(self._p(path)):
            self.fs.rm(self._p(path), recursive=True)

    def open(self, path: str, mode: str = "rb") -> IO[Any]:
        handle: IO[Any] = self.fs.open(self._p(path), mode)
        return handle


def get_storage(root: str | Path, **storage_options: Any) -> Storage:
    root_str = str(root)
    if "://" in root_str and not root_str.startswith("file://"):
        return FsspecStorage(root_str, **storage_options)
    return LocalStorage(root_str)


__all__ = ["FsspecStorage", "LocalStorage", "Storage", "get_storage"]
