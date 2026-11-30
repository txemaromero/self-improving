"""Replay data: RedPajama sample (~1B tokens, Ap. A.2) mixed into continued pretraining.

Sources:
* ``hf``: ``togethercomputer/RedPajama-Data-1T-Sample`` (official EntiGraph code), streamed and cut at
  ``max_tokens`` (needs Hub access, DECISIONS D-ENV-2);
* ``local``: a ``.jsonl`` (field ``text``) or ``.txt`` file;
* ``synthetic``: generic generated text for ``smoke`` runs (no download).
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.repro import derive_seed

REDPAJAMA_SAMPLE = "togethercomputer/RedPajama-Data-1T-Sample"


class ReplayConfig(StrictModel):
    source: Literal["synthetic", "local", "hf"] = "synthetic"
    path: str | None = None
    hf_id: str = REDPAJAMA_SAMPLE
    max_tokens: int = Field(default=1_000_000_000, gt=0)  # Ap. A.2: ~1B tokens of RedPajama
    n_docs_synthetic: int = Field(default=300, gt=0)


_TOPICS = ["weather", "cooking", "football", "history", "gardening", "music", "travel", "science"]
_SENTENCES = [
    "Many people enjoy {t} on the weekend.",
    "There are several books about {t} in the local library.",
    "Experts on {t} often disagree about the basics.",
    "A short guide to {t} can help beginners.",
    "The history of {t} goes back many centuries.",
    "Online forums discuss {t} every day.",
]


def synthetic_replay_texts(n_docs: int, seed: int) -> Iterator[str]:
    rng = random.Random(derive_seed(seed, "replay-synthetic"))
    for _ in range(n_docs):
        t = rng.choice(_TOPICS)
        yield " ".join(rng.choice(_SENTENCES).format(t=t) for _ in range(rng.randint(4, 9)))


def iter_replay_texts(cfg: ReplayConfig, seed: int = 0) -> Iterator[str]:
    """Yield replay documents; the caller stops once ``max_tokens`` have been packed."""
    if cfg.source == "synthetic":
        yield from synthetic_replay_texts(cfg.n_docs_synthetic, seed)
    elif cfg.source == "local":
        if not cfg.path:
            raise ValueError("replay.source=local needs replay.path")
        p = Path(cfg.path)
        with p.open(encoding="utf-8") as fh:
            if p.suffix == ".jsonl":
                for line in fh:
                    if line.strip():
                        yield json.loads(line)["text"]
            else:
                yield from (block for block in fh.read().split("\n\n") if block.strip())
    else:
        from datasets import load_dataset

        ds = load_dataset(cfg.hf_id, split="train", streaming=True)
        for row in ds:
            yield row["text"]
