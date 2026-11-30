"""Run directories: ``<storage_root>/<module>/<name>/<run_id>/`` with resolved config and manifest.

The default ``run_id`` is derived from the config hash, so re-running the same config lands in the same
directory and ``--resume`` picks up where it stopped (docs/ARCHITECTURE.md §3.12).
"""

from __future__ import annotations

from pathlib import Path

from csia.core.config.loader import dump_yaml
from csia.core.config.schema import ExperimentConfig
from csia.core.repro import RunManifest, stable_hash


def run_dir_for(cfg: ExperimentConfig, module: str) -> Path:
    payload = cfg.model_dump(mode="json")
    payload["run"].pop("run_id", None)
    run_id = cfg.run.run_id or f"{cfg.run.name}-{stable_hash(payload, 8)}"
    return Path(cfg.run.storage_root) / module / cfg.run.name / run_id


def prepare_run_dir(cfg: ExperimentConfig, module: str, *, repo_dir: str | Path = ".") -> Path:
    path = run_dir_for(cfg, module)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.resolved.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
    RunManifest.collect(cfg.run.seed, cfg.model_dump(mode="json"), repo_dir, module=module).write(
        path / "manifest.json"
    )
    return path
