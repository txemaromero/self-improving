"""UltraChat for instruction tuning (EntiGraph Instruct / Raw Instruct, §2.4.3, Ap. A.2).

``HuggingFaceH4/ultrachat_200k`` (official EntiGraph code), formatted with the Llama 3.1 8B Instruct chat
template (~250M tokens). For ``smoke`` a tiny synthetic chat set is generated locally.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.repro import derive_seed

ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
Message = dict[str, str]


class InstructDataConfig(StrictModel):
    source: Literal["synthetic", "hf"] = "synthetic"
    hf_id: str = ULTRACHAT
    split: str = "train_sft"
    max_conversations: int | None = None
    n_synthetic: int = Field(default=64, gt=0)


def synthetic_conversations(n: int, seed: int) -> Iterator[list[Message]]:
    rng = random.Random(derive_seed(seed, "instruct-synthetic"))
    topics = ["a lighthouse", "a violin", "a map", "a garden", "a telescope", "a harbor"]
    for _ in range(n):
        t = rng.choice(topics)
        yield [
            {"role": "user", "content": f"Tell me something about {t}."},
            {
                "role": "assistant",
                "content": f"Here is a short note about {t}. It is useful and interesting.",
            },
        ]


def iter_conversations(cfg: InstructDataConfig, seed: int = 0) -> Iterator[list[Message]]:
    if cfg.source == "synthetic":
        yield from synthetic_conversations(cfg.n_synthetic, seed)
        return
    from datasets import load_dataset

    ds = load_dataset(cfg.hf_id, split=cfg.split, streaming=True)
    for i, row in enumerate(ds):
        if cfg.max_conversations is not None and i >= cfg.max_conversations:
            break
        yield list(row["messages"])
