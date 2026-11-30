"""Metrics logging: ``metrics.jsonl`` always, rich console, optional wandb."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from types import TracebackType
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

_console = Console(stderr=True)


def setup_logging(level: int | str = logging.INFO) -> None:
    root = logging.getLogger()
    if any(isinstance(h, RichHandler) for h in root.handlers):
        root.setLevel(level)
        return
    handler = RichHandler(console=_console, show_path=False, rich_tracebacks=True)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)
    root.setLevel(level)
    # Third-party libraries are chatty at INFO (accelerate logs every checkpoint file).
    for name in ("accelerate", "httpx", "httpx2", "urllib3", "datasets", "filelock", "faiss", "faiss.loader"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # transformers draws a progress bar for every checkpoint shard it writes or loads
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
    except ImportError:  # pragma: no cover - transformers is a base dependency
        pass


class MetricsLogger:
    """Append-only JSONL of ``{"step", "time", **metrics}`` plus optional wandb mirroring."""

    def __init__(
        self,
        path: str | Path,
        *,
        wandb: bool = False,
        wandb_project: str = "csia",
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        console: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.console = console
        self._wandb: Any = None
        self._t0 = time.time()
        if wandb:
            try:
                import wandb as wandb_mod
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "tracking.wandb is on but wandb is not installed (extra [tracking])"
                ) from exc
            self._wandb = wandb_mod.init(project=wandb_project, name=run_name, config=config or {})

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        record = {"step": step, "time": round(time.time() - self._t0, 3), **metrics}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)
        if self.console:
            shown = " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()
            )
            _console.print(f"[dim]step {step}[/dim] {shown}")

    def close(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None

    def __enter__(self) -> MetricsLogger:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


def read_metrics(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


__all__ = ["MetricsLogger", "read_metrics", "setup_logging"]
