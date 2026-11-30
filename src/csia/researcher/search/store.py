"""Per-epoch persistence of a search run (resumable).

Layout of a search directory::

    search.json                 config hash, environment, β and progress
    epoch_000.ideas.jsonl       ideas generated for the epoch (written before execution)
    epoch_000.jsonl             one record per idea after execution (idea, kind, value, metric, status, …)

An interrupted epoch resumes from its saved ideas (identical prompts, so cached LLM calls are free and the
executor's content-hash idempotency skips finished runs). A finished epoch is never recomputed.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from csia.core.data import read_jsonl, write_jsonl


class ConfigMismatch(RuntimeError):
    pass


class SearchStore:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "search.json"

    # ------------------------------------------------------------------ metadata
    def open(self, config_hash: str, meta: dict[str, Any], *, allow_mismatch: bool = False) -> dict[str, Any]:
        if self.meta_path.exists():
            old = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if old.get("config_hash") != config_hash and not allow_mismatch:
                raise ConfigMismatch(
                    f"{self.dir} holds a search with another configuration ({old.get('config_hash')} != "
                    f"{config_hash}); use a new run directory or --no-resume"
                )
            return dict(old)
        data = {"config_hash": config_hash, **meta}
        self.meta_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        return data

    def update_meta(self, **fields: Any) -> None:
        data = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}
        data.update(fields)
        self.meta_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    # ------------------------------------------------------------------ epochs
    def ideas_path(self, t: int) -> Path:
        return self.dir / f"epoch_{t:03d}.ideas.jsonl"

    def results_path(self, t: int) -> Path:
        return self.dir / f"epoch_{t:03d}.jsonl"

    def has_results(self, t: int) -> bool:
        return self.results_path(t).exists()

    def save_ideas(self, t: int, ideas: list[dict[str, Any]]) -> None:
        tmp = self.ideas_path(t).with_suffix(".tmp")
        write_jsonl(tmp, ideas)
        tmp.replace(self.ideas_path(t))

    def load_ideas(self, t: int) -> list[dict[str, Any]] | None:
        p = self.ideas_path(t)
        return list(read_jsonl(p)) if p.exists() else None

    def save_results(self, t: int, records: list[dict[str, Any]]) -> None:
        tmp = self.results_path(t).with_suffix(".tmp")
        write_jsonl(tmp, records)
        tmp.replace(self.results_path(t))

    def load_results(self, t: int) -> list[dict[str, Any]]:
        return list(read_jsonl(self.results_path(t)))

    def completed_epochs(self) -> list[int]:
        out = []
        t = 0
        while self.has_results(t):
            out.append(t)
            t += 1
        return out

    def all_records(self) -> Iterator[dict[str, Any]]:
        for t in self.completed_epochs():
            yield from self.load_results(t)
