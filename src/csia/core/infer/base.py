"""Sampling interface shared by the HF and vLLM backends (docs/ARCHITECTURE.md §3.7)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SamplingParams:
    n: int = 1
    temperature: float = 1.0  # 0 => greedy
    top_p: float = 1.0
    max_new_tokens: int = 256
    stop: tuple[str, ...] = ()
    seed: int | None = 0
    min_new_tokens: int = 0


@dataclass(frozen=True)
class Sample:
    text: str
    num_tokens: int
    finish_reason: str  # "stop" (stop string), "eos", "length"
    stop_string: str | None = None
    token_ids: tuple[int, ...] = field(default_factory=tuple)


Prompt = str | Sequence[int]


class Generator(ABC):
    """``generate(prompts, params)`` returns, for each prompt, ``params.n`` samples."""

    tokenizer: Any

    @abstractmethod
    def generate(
        self,
        prompts: Sequence[Prompt],
        params: SamplingParams,
        *,
        logits_processors: Sequence[Any] | None = None,
    ) -> list[list[Sample]]: ...

    def continue_generation(
        self, prefix: str, params: SamplingParams, *, logits_processors: Sequence[Any] | None = None
    ) -> list[Sample]:
        """Generate a continuation of ``prefix`` (the primitive for segment-wise decoding such as budget
        forcing: generate, edit the text, continue)."""
        return self.generate([prefix], params, logits_processors=logits_processors)[0]

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])


def truncate_at_stop(text: str, stop: Sequence[str]) -> tuple[str, str | None]:
    best: tuple[int, str] | None = None
    for s in stop:
        if s:
            i = text.find(s)
            if i != -1 and (best is None or i < best[0]):
                best = (i, s)
    return (text, None) if best is None else (text[: best[0]], best[1])
