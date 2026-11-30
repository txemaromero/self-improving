"""``transformers.generate`` backend: works everywhere (CPU/GPU), used for ``smoke`` and as fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from csia.core.infer.base import Generator, Prompt, Sample, SamplingParams, truncate_at_stop


class ForbidTokensProcessor(LogitsProcessor):
    """Set the logits of ``token_ids`` to -inf (e.g. suppress the end-of-thinking delimiter, §4.4.1)."""

    def __init__(self, token_ids: Sequence[int]) -> None:
        self.token_ids = list(token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.token_ids:
            scores[:, self.token_ids] = -float("inf")
        return scores


class _StopOnStrings(StoppingCriteria):
    """Per-sequence stop when any stop string appears in the newly generated text."""

    def __init__(self, tokenizer: Any, stop: Sequence[str], prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.stop = [s for s in stop if s]
        self.prompt_len = prompt_len
        self.max_stop_chars = max((len(s) for s in self.stop), default=0)

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any
    ) -> torch.BoolTensor:
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if not self.stop:
            return done  # type: ignore[return-value]
        # Decode only a tail window long enough to contain any stop string.
        window = max(8, self.max_stop_chars + 8)
        for i in range(input_ids.shape[0]):
            new = input_ids[i, self.prompt_len :]
            tail = self.tokenizer.decode(new[-window:], skip_special_tokens=False)
            done[i] = any(s in tail for s in self.stop)
        return done  # type: ignore[return-value]


class HFGenerator(Generator):
    def __init__(self, model: Any, tokenizer: Any, *, batch_size: int = 8, device: str | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.device = torch.device(device) if device else next(model.parameters()).device
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.model.eval()

    def _encode(self, prompts: Sequence[Prompt]) -> list[list[int]]:
        out: list[list[int]] = []
        for p in prompts:
            if isinstance(p, str):
                out.append(list(self.tokenizer(p, add_special_tokens=False)["input_ids"]))
            else:
                out.append([int(t) for t in p])
        return out

    @torch.no_grad()
    def generate(
        self,
        prompts: Sequence[Prompt],
        params: SamplingParams,
        *,
        logits_processors: Sequence[Any] | None = None,
    ) -> list[list[Sample]]:
        encoded = self._encode(prompts)
        results: list[list[Sample]] = []
        pad = int(self.tokenizer.pad_token_id)
        eos = self.tokenizer.eos_token_id
        for start in range(0, len(encoded), self.batch_size):
            chunk = encoded[start : start + self.batch_size]
            width = max(1, max(len(c) for c in chunk))
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for i, c in enumerate(chunk):  # left padding
                if c:
                    ids[i, width - len(c) :] = torch.tensor(c)
                    mask[i, width - len(c) :] = 1
            if params.seed is not None:
                torch.manual_seed(params.seed + start)
            greedy = params.temperature <= 0
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": params.max_new_tokens,
                "min_new_tokens": params.min_new_tokens or None,
                "do_sample": not greedy,
                "num_return_sequences": params.n,
                "pad_token_id": pad,
                "eos_token_id": eos,
            }
            if not greedy:
                gen_kwargs.update(temperature=params.temperature, top_p=params.top_p)
            for proc in logits_processors or []:
                reset = getattr(proc, "reset", None)  # stateful processors restart for every chunk
                if callable(reset):
                    reset()
            procs = LogitsProcessorList(list(logits_processors or []))
            stops = (
                StoppingCriteriaList([_StopOnStrings(self.tokenizer, params.stop, width)])
                if params.stop
                else None
            )
            out = self.model.generate(
                input_ids=ids.to(self.device),
                attention_mask=mask.to(self.device),
                logits_processor=procs,
                stopping_criteria=stops,
                **gen_kwargs,
            )
            new_tokens = out[:, width:].cpu()
            for i in range(len(chunk)):
                samples: list[Sample] = []
                for j in range(params.n):
                    row = new_tokens[i * params.n + j].tolist()
                    finish = "length"
                    if eos is not None and eos in row:
                        row = row[: row.index(eos)]
                        finish = "eos"
                    while row and row[-1] == pad:
                        row.pop()
                    text = self.tokenizer.decode(row, skip_special_tokens=False)
                    text, hit = truncate_at_stop(text, params.stop)
                    if hit is not None:
                        finish = "stop"
                        row = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
                    samples.append(Sample(text, len(row), finish, hit, tuple(row)))
                results.append(samples)
        return results
