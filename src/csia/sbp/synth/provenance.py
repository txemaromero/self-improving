"""The no-distillation constraint (§3.2, §3.3.2).

"The defining constraint is that distillation is forbidden—the data synthesizer is trained from the same
pretraining corpus, not from a stronger external model." The synthesizer is initialised "at the pretrained
checkpoint (3.1)", the baseline pretrained on D_pretrain.

We enforce it twice:

* statically, :func:`check_config` rejects any configuration where the synthesizer or the generator is not
  the run's own model (external LLMs may only appear as analysis judges and the embedder is allowed,
  DECISIONS D-SBP-8);
* at run time, every checkpoint our pretraining writes carries ``sbp_provenance.json`` with the hash of
  the D_pretrain it was trained on; synthesizer-tuning refuses an initial checkpoint whose provenance does
  not match the current D_pretrain, and generation refuses a model that is not a synthesizer of this
  D_pretrain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROVENANCE = "sbp_provenance.json"


class DistillationError(RuntimeError):
    """An external model would generate SBP training data."""


def write_provenance(model_dir: str | Path, *, role: str, d_pretrain_hash: str, **extra: Any) -> Path:
    path = Path(model_dir) / PROVENANCE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"role": role, "d_pretrain_hash": d_pretrain_hash, **extra}, indent=2), encoding="utf-8"
    )
    return path


def read_provenance(model_dir: str | Path) -> dict[str, Any]:
    path = Path(model_dir) / PROVENANCE
    if not path.exists():
        raise DistillationError(
            f"{model_dir} has no {PROVENANCE}: only checkpoints pretrained on D_pretrain by this pipeline "
            "may initialise or act as the synthesizer"
        )
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def require_provenance(model_dir: str | Path, *, roles: tuple[str, ...], d_pretrain_hash: str) -> None:
    prov = read_provenance(model_dir)
    if prov.get("role") not in roles:
        raise DistillationError(f"{model_dir} has role {prov.get('role')!r}; expected one of {roles}")
    if prov.get("d_pretrain_hash") != d_pretrain_hash:
        raise DistillationError(
            f"{model_dir} was trained on a different D_pretrain ({prov.get('d_pretrain_hash')} != "
            f"{d_pretrain_hash})"
        )


def check_config(raw: dict[str, Any]) -> None:
    """Static check on the resolved config dictionary (before any work starts)."""
    synth_tune = raw.get("synth_tune", {}) or {}
    init = synth_tune.get("init_from", "baseline")
    if init != "baseline":
        raise DistillationError(
            f"synth_tune.init_from={init!r}: the synthesizer must start from this run's baseline checkpoint"
        )
    gen = (raw.get("synthesize", {}) or {}).get("generate", raw.get("generate", {})) or {}
    model = gen.get("model", "synthesizer")
    if model != "synthesizer":
        raise DistillationError(
            f"generate.model={model!r}: synthetic pretraining data may only come from the synthesizer "
            "trained on D_pretrain (external LLMs are allowed only as analysis judges)"
        )
