"""The Tinker backend of the RL ideator (App. C.2; DECISIONS D-RES-19, D-RES-27).

The thesis trains Qwen3-30B-A3B with "the standard GRPO algorithm" (App. C.2.1, L7116–7117) through the
Tinker API. This :class:`PolicyTrainer` uses the official SDK (``pip install tinker``, Apache-2.0; written
against its public interface at version 0.40.1):

* ``sample``: one ``SamplingClient`` per policy version; the prompt goes through the model's chat template
  and ``n`` completions are sampled with their per-token log-probabilities, kept for the next update.
* ``update``: one GRPO step with Tinker's ``importance_sampling`` loss. Each rollout is a ``Datum`` in the
  next-token layout: ``model_input`` = prompt + completion without its last token, ``target_tokens`` shifted by
  one, the sampler's ``logprobs`` and the group-normalised advantage on the completion tokens (zeros on the
  prompt). Then ``optim_step`` with Adam, a checkpoint (``save_state``, so an interrupted run can resume with
  ``rl.tinker_init_state``) and a new sampling client with the updated weights.

Not in the thesis (D-RES-13, D-RES-27): LoRA rank (Tinker's default, 32), learning rate, temperature, KL (none).
The API key comes from ``TINKER_API_KEY`` (secrets only from the environment). Nothing here runs in
the tests against the real service: they inject a fake SDK.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from typing import Any

log = logging.getLogger(__name__)


class TinkerPolicy:
    def __init__(self, cfg: Any, *, sdk: Any | None = None) -> None:
        self.cfg = cfg
        try:
            self.tinker = sdk or importlib.import_module("tinker")
        except ImportError as exc:  # optional extra
            raise ImportError("rl.backend=tinker needs the Tinker SDK: uv sync --extra tinker") from exc
        self.service = self.tinker.ServiceClient()  # reads TINKER_API_KEY from the environment
        if cfg.tinker_init_state:
            self.training = self.service.create_training_client_from_state(cfg.tinker_init_state).result()
        else:
            self.training = self.service.create_lora_training_client(
                base_model=cfg.model, rank=cfg.lora_rank, seed=cfg.seed
            ).result()
        self.tokenizer = self.training.get_tokenizer()
        self.sampler = self.training.save_weights_and_get_sampling_client().result()
        self.step = 0
        self.last_state: str | None = cfg.tinker_init_state
        self._rollouts: list[tuple[list[int], list[int], list[float]]] = []

    # ------------------------------------------------------------------ helpers
    def prompt_tokens(self, prompt: str) -> list[int]:
        """The single RL prompt as a user turn of the model's chat template, ready for generation."""
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    # ------------------------------------------------------------------ PolicyTrainer
    def sample(self, prompt: str, n: int, *, max_tokens: int, seed: int) -> list[str]:
        types = self.tinker.types
        ptoks = self.prompt_tokens(prompt)
        params = types.SamplingParams(max_tokens=max_tokens, temperature=self.cfg.temperature, seed=seed)
        resp = self.sampler.sample(
            prompt=types.ModelInput.from_ints(ptoks), num_samples=n, sampling_params=params
        ).result()
        self._rollouts, texts = [], []
        for seq in resp.sequences:
            tokens, logprobs = list(seq.tokens), seq.logprobs
            if logprobs is None or len(logprobs) != len(tokens):
                raise RuntimeError(
                    "Tinker returned no per-token sampling logprobs (the importance-sampling loss needs them)"
                )
            self._rollouts.append((ptoks, tokens, [float(x) for x in logprobs]))
            texts.append(self.tokenizer.decode(tokens, skip_special_tokens=True))
        return texts

    def datums(self, advantages: Sequence[float]) -> list[Any]:
        """One ``Datum`` per rollout of the last ``sample`` call, in the next-token layout (module docstring)."""
        types = self.tinker.types
        out = []
        for (ptoks, toks, lps), adv in zip(self._rollouts, advantages, strict=True):
            if not toks:
                continue
            full = ptoks + toks
            pad = len(ptoks) - 1  # targets before the first completion token belong to the prompt
            out.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(full[:-1]),
                    loss_fn_inputs={
                        "target_tokens": full[1:],
                        "logprobs": [0.0] * pad + lps,
                        "advantages": [0.0] * pad + [float(adv)] * len(toks),
                    },
                )
            )
        return out

    def update(
        self, prompt: str, completions: Sequence[str], advantages: Sequence[float]
    ) -> dict[str, float]:
        if len(completions) != len(self._rollouts):
            raise ValueError(
                f"update got {len(completions)} completions for {len(self._rollouts)} sampled rollouts"
            )
        if not any(abs(a) > 0 for a in advantages):  # equal rewards: GRPO's gradient is zero, skip the step
            return {"skipped": 1.0, "n_datums": 0.0}
        data = self.datums(advantages)
        fwd = self.training.forward_backward(data, "importance_sampling").result()
        self.training.optim_step(self.tinker.types.AdamParams(learning_rate=self.cfg.learning_rate)).result()
        self.step += 1
        self.last_state = self.training.save_state(f"csia-rl-step-{self.step:04d}").result().path
        log.info("tinker: step %d saved as %s (resume with rl.tinker_init_state)", self.step, self.last_state)
        self.sampler = self.training.save_weights_and_get_sampling_client().result()
        metrics = {
            k: float(v)
            for k, v in (getattr(fwd, "metrics", None) or {}).items()
            if isinstance(v, (int, float))
        }
        return {**metrics, "n_datums": float(len(data)), "step": float(self.step)}
