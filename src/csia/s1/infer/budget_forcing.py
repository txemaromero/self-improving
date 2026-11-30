"""Budget forcing: a decoding-time intervention on the length of the thinking phase (§4.4.1).

* **Maximum**: when the thinking budget is used up, append the end-of-thinking delimiter and optionally
  ``"Final Answer:"`` so the model early-exits and answers.
* **Minimum**: suppress the end-of-thinking delimiter and append ``"Wait"`` so the model keeps reflecting;
  ``num_ignore`` = how many times (Fig. 4.5a: 2/4/6; 0 = no forcing). Optionally also a minimum number of
  thinking tokens (``min_thinking_tokens``).

The end-of-thinking delimiter is ``<|im_start|>answer`` (App. B.4.5). Following the official
implementation (README of github.com/simplescaling/s1, Apache-2.0) the thinking phase stops on
``<|im_start|>`` or ``<|im_end|>``, the trace (plus "Wait") is fed back for continuation with the remaining
budget, and the answer phase then generates until ``<|im_end|>``.

Two strategies to suppress the delimiter:

* ``stop_and_trim`` (works with vLLM and HF): stop at the delimiter, drop it, append "Wait", continue;
* ``logits_processor`` (HF only): forbid the delimiter's first token during thinking until the minimum
  number of thinking tokens has been produced (no "Wait" insertion for that part).

Generation is batched across prompts: every round sends all unfinished prompts with the largest
remaining budget and truncates each output to its own budget by token ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from pydantic import Field
from transformers import LogitsProcessor

from csia.core.config.schema import StrictModel
from csia.core.infer import Generator, SamplingParams
from csia.s1.prompts import ANSWER, IM_END, IM_START, THINK

DEFAULT_CONTINUATION = ("Wait",)  # §4.4.1; other strings only as future work (DECISIONS D-S1-7)


class BudgetForcingConfig(StrictModel):
    max_thinking_tokens: int | None = Field(default=None, gt=0)
    num_ignore: int = Field(default=0, ge=0)  # times the end-of-thinking delimiter is suppressed
    min_thinking_tokens: int | None = Field(default=None, gt=0)
    continuation_strings: list[str] = Field(default_factory=lambda: list(DEFAULT_CONTINUATION))
    final_answer_prefix: str | None = "Final Answer:"  # appended only on a forced early exit
    strategy: Literal["stop_and_trim", "logits_processor"] = "stop_and_trim"
    max_answer_tokens: int = Field(default=32_768, gt=0)
    # Cap on the thinking phase when no maximum budget is forced (official README: MAX_TOKENS_THINKING = 32000
    # "usually ensures there is enough space for the model to still answer").
    thinking_cap_tokens: int = Field(default=32_000, gt=0)
    temperature: float = Field(default=0.0, ge=0)  # §4.4.2: greedy, pass@1
    top_p: float = Field(default=1.0, gt=0, le=1)
    seed: int = 0
    max_rounds: int = Field(default=64, gt=0)  # safety cap on thinking continuations


@dataclass
class ForcedSample:
    prompt: str
    thinking: str = ""
    answer: str = ""
    thinking_tokens: int = 0
    answer_tokens: int = 0
    n_ignored: int = 0  # how many times "Wait" was appended
    forced_exit: bool = False  # True if the maximum budget cut the thinking
    rounds: int = 0
    continuations: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{THINK}\n{self.thinking}\n{ANSWER}\n{self.answer}"


class _ForbidUntil(LogitsProcessor):
    """Forbid ``token_ids`` until ``min_new`` tokens have been generated after the prompt."""

    def __init__(self, token_ids: Sequence[int], min_new: int) -> None:
        self.token_ids = list(token_ids)
        self.min_new = min_new
        self.prompt_len: int | None = None

    def reset(self) -> None:
        """Called by :class:`HFGenerator` before each generation chunk (prompt widths differ)."""
        self.prompt_len = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.prompt_len is None:
            self.prompt_len = input_ids.shape[1]
        if input_ids.shape[1] - self.prompt_len < self.min_new:
            scores[:, self.token_ids] = -float("inf")
        return scores


class BudgetForcer:
    def __init__(self, generator: Generator, cfg: BudgetForcingConfig) -> None:
        self.gen = generator
        self.cfg = cfg

    def _tokens(self, text: str) -> int:
        return self.gen.count_tokens(text) if text else 0

    def _cut(self, token_ids: Sequence[int], budget: int) -> str:
        return str(self.gen.tokenizer.decode(list(token_ids)[:budget], skip_special_tokens=False))

    def _processors(self, already: int) -> list[Any] | None:
        cfg = self.cfg
        if cfg.strategy != "logits_processor" or not cfg.min_thinking_tokens:
            return None
        remaining_min = cfg.min_thinking_tokens - already
        if remaining_min <= 0:
            return None
        first = self.gen.tokenizer(IM_START, add_special_tokens=False)["input_ids"][:1]
        end = self.gen.tokenizer(IM_END, add_special_tokens=False)["input_ids"][:1]
        return [_ForbidUntil([*first, *end], remaining_min)]

    def _wants_more(self, s: ForcedSample) -> bool:
        cfg = self.cfg
        below_min = cfg.min_thinking_tokens is not None and s.thinking_tokens < cfg.min_thinking_tokens
        return s.n_ignored < cfg.num_ignore or (cfg.strategy == "stop_and_trim" and below_min)

    def run(self, prompts: Sequence[str]) -> list[ForcedSample]:
        """``prompts`` are chat prefixes ending with the assistant header (see :func:`chat_prefix`)."""
        cfg = self.cfg
        samples = [ForcedSample(prompt=p) for p in prompts]
        active = list(range(len(samples)))
        rnd = 0
        while active and rnd < cfg.max_rounds:
            budgets = []
            for i in active:
                remaining = (
                    None
                    if cfg.max_thinking_tokens is None
                    else cfg.max_thinking_tokens - samples[i].thinking_tokens
                )
                budgets.append(remaining)
            limit = max((b for b in budgets if b is not None), default=cfg.thinking_cap_tokens)
            params = SamplingParams(
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_new_tokens=max(1, limit),
                stop=(IM_START, IM_END),
                seed=cfg.seed + rnd,
                min_new_tokens=1 if rnd > 0 else 0,
            )
            texts = [f"{samples[i].prompt}{THINK}\n{samples[i].thinking}" for i in active]
            procs = self._processors(min(samples[i].thinking_tokens for i in active))
            outs = self.gen.generate(texts, params, logits_processors=procs)
            next_active = []
            for i, budget, out in zip(active, budgets, outs, strict=True):
                s = samples[i]
                o = out[0]
                text, n = o.text, o.num_tokens
                hit_cap = False
                if budget is not None and n >= budget:
                    text, n, hit_cap = self._cut(o.token_ids, budget), budget, True
                s.thinking += text
                s.thinking_tokens += n
                s.rounds += 1
                if hit_cap or (budget is not None and s.thinking_tokens >= (cfg.max_thinking_tokens or 0)):
                    s.forced_exit = True
                    continue
                if o.finish_reason == "length":  # ran out of generation room without a delimiter
                    s.forced_exit = True
                    continue
                if self._wants_more(s):
                    cont = cfg.continuation_strings[s.n_ignored % len(cfg.continuation_strings)]
                    s.thinking += cont
                    s.thinking_tokens += self._tokens(cont)
                    s.continuations.append(cont)
                    s.n_ignored += 1
                    next_active.append(i)
            active = next_active
            rnd += 1
        self._answer(samples)
        return samples

    def _answer(self, samples: list[ForcedSample]) -> None:
        cfg = self.cfg
        prefixes = []
        for s in samples:
            suffix = f"\n{ANSWER}\n"
            if s.forced_exit and cfg.final_answer_prefix:
                suffix += cfg.final_answer_prefix
            prefixes.append(f"{s.prompt}{THINK}\n{s.thinking}{suffix}")
        params = SamplingParams(
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_answer_tokens,
            stop=(IM_END,),
            seed=cfg.seed + 10_000,
        )
        for s, out in zip(samples, self.gen.generate(prefixes, params), strict=True):
            o = out[0]
            prefix = cfg.final_answer_prefix if s.forced_exit and cfg.final_answer_prefix else ""
            s.answer = prefix + o.text
            s.answer_tokens = o.num_tokens
