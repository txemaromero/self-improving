"""Verify Hugging Face dataset/model identifiers (docs/DECISIONS.md D-ENV-2).

huggingface.co is unreachable from the development machine, so identifiers in DECISIONS §4 come from
the official repositories' code; this check must be run from a network with Hub access before any
``dev`` run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from csia.core.config.loader import yaml_load

RepoType = Literal["dataset", "model"]


@dataclass(frozen=True)
class IdCheck:
    repo_type: RepoType
    repo_id: str
    exists: bool
    license: str | None = None
    gated: str | bool | None = None
    error: str | None = None


def load_id_list(path: str | Path) -> list[tuple[RepoType, str]]:
    """YAML: ``{datasets: [...], models: [...]}``."""
    with Path(path).open(encoding="utf-8") as fh:
        data: dict[str, Any] = yaml_load(fh.read()) or {}
    out: list[tuple[RepoType, str]] = [("dataset", str(d)) for d in data.get("datasets", []) or []]
    out += [("model", str(m)) for m in data.get("models", []) or []]
    return out


def check_ids(ids: list[tuple[RepoType, str]], api: Any = None) -> list[IdCheck]:
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    results: list[IdCheck] = []
    for repo_type, repo_id in ids:
        try:
            info = api.repo_info(repo_id, repo_type=repo_type)
        except Exception as exc:
            results.append(IdCheck(repo_type, repo_id, False, error=f"{type(exc).__name__}: {exc}"[:200]))
            continue
        card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
        lic = None
        if card is not None:
            lic = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
        results.append(
            IdCheck(
                repo_type,
                repo_id,
                True,
                license=None if lic is None else str(lic),
                gated=getattr(info, "gated", None),
            )
        )
    return results
