"""vLLM backend (extra ``[gpu]``, Linux + CUDA). Imported lazily; untested on the CPU dev machine.

Per-request logits processors are not available in recent vLLM engines; budget forcing therefore uses
the ``stop_and_trim`` strategy with vLLM (generate until the end-of-thinking delimiter as a stop string,
then append "Wait" and continue) — docs/ARCHITECTURE.md §5.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from csia.core.infer.base import Generator, Prompt, Sample, SamplingParams


class VLLMGenerator(Generator):
    def __init__(
        self,
        model_path: str,
        *,
        dtype: str = "bfloat16",
        tensor_parallel_size: int = 1,
        seed: int = 0,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        **engine_kwargs: Any,
    ) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("vLLM is not installed; install the [gpu] extra or use HFGenerator") from exc
        self.llm = LLM(
            model=model_path,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            **engine_kwargs,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(
        self,
        prompts: Sequence[Prompt],
        params: SamplingParams,
        *,
        logits_processors: Sequence[Any] | None = None,
    ) -> list[list[Sample]]:  # pragma: no cover - needs a GPU
        from vllm import SamplingParams as VSP

        if logits_processors:
            raise NotImplementedError(
                "per-request logits processors are not supported with vLLM here; use the stop_and_trim "
                "strategy (stop strings + continuation) or HFGenerator"
            )
        sp = VSP(
            n=params.n,
            temperature=max(params.temperature, 0.0),
            top_p=params.top_p,
            max_tokens=params.max_new_tokens,
            min_tokens=params.min_new_tokens,
            stop=list(params.stop) or None,
            seed=params.seed,
        )
        inputs: list[Any] = [
            p if isinstance(p, str) else {"prompt_token_ids": [int(t) for t in p]} for p in prompts
        ]
        outputs = self.llm.generate(inputs, sp, use_tqdm=False)
        results: list[list[Sample]] = []
        for out in outputs:
            samples = []
            for c in out.outputs:
                reason = (
                    "stop"
                    if c.finish_reason == "stop" and c.stop_reason is not None
                    else ("eos" if c.finish_reason == "stop" else "length")
                )
                hit = c.stop_reason if isinstance(c.stop_reason, str) else None
                samples.append(Sample(c.text, len(c.token_ids), reason, hit, tuple(c.token_ids)))
            results.append(samples)
        return results
