"""Seeding and run provenance (docs/ARCHITECTURE.md §3.2)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_TRACKED_PACKAGES = (
    "csia",
    "torch",
    "transformers",
    "accelerate",
    "datasets",
    "tokenizers",
    "numpy",
    "scipy",
    "pydantic",
    "faiss-cpu",
    "datasketch",
    "vllm",
    "anthropic",
    "openai",
    "lm-eval",
)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and Torch (CPU and CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a base dependency
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - no GPU in CI
        torch.cuda.manual_seed_all(seed)


def derive_seed(base: int, *names: object) -> int:
    """Stable child seed from a base seed and a path of names.

    Independent of call order and parallelism, e.g. ``derive_seed(s, "entigraph", "triplets", doc_id)``.
    """
    h = hashlib.blake2b(digest_size=8)
    h.update(str(base).encode())
    for n in names:
        h.update(b"\x1f")
        h.update(str(n).encode())
    return int.from_bytes(h.digest(), "big") % (2**31 - 1)


def stable_hash(obj: Any, length: int = 16) -> str:
    """sha256 of the canonical JSON encoding of ``obj`` (sorted keys, no whitespace)."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"cpu_count": os.cpu_count(), "machine": platform.machine()}
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():  # pragma: no cover
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:  # pragma: no cover
        pass
    return info


@dataclass
class RunManifest:
    """Provenance stored next to every artifact."""

    seed: int
    config_hash: str
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_commit: str = "nogit"
    git_dirty: bool = False
    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)
    packages: dict[str, str] = field(default_factory=_package_versions)
    hardware: dict[str, Any] = field(default_factory=_hardware)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def collect(cls, seed: int, config: Any, repo_dir: str | Path = ".", **extra: Any) -> RunManifest:
        repo = Path(repo_dir)
        commit = _git(["rev-parse", "HEAD"], repo)
        status = _git(["status", "--porcelain"], repo)
        return cls(
            seed=seed,
            config_hash=stable_hash(config),
            git_commit=commit or "nogit",
            git_dirty=bool(status),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
