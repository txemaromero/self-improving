"""Reinforcement learning from execution reward (App. C.2; optional).

The thesis finetunes the ideator "with the standard GRPO algorithm" (L7116–7117) on Qwen3-30B-A3B through
the Tinker API (L7150–7151):

* prompt batch size one — "we have only one prompt per environment. In the prompt, we provide the baseline
  codebase and ask the model to generate new ideas to improve the baseline" (L7119–7122);
* group size 256 (post-training environment) / 128 (pre-training environment) (L7128–7134);
* max output 8,192 tokens; "feed only the extracted ideas to the automated executor, excluding the thinking
  trace" (L7136–7140);
* reward = accuracy, or 1/loss, and 0 for failed executions (L7142–7150);
* average and max reward per epoch are logged (Fig. C.1).

Not in the thesis (DECISIONS D-RES-13): learning rate, KL, LoRA, sampling temperature, the executor model.
Rollouts without a parseable idea get reward 0 like failed executions (our choice). Backends implement
:class:`PolicyTrainer`: ``mock`` (a categorical policy over candidate completions, for tests) and ``hf`` (a
local ``transformers`` causal LM, policy gradient with group-normalised advantages and no KL); ``tinker``
is the thesis' service and is not implemented here (no client library available offline).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Literal, Protocol

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import read_jsonl, write_jsonl
from csia.core.repro import derive_seed
from csia.researcher.ideator.parse import Idea, parse_ideas
from csia.researcher.ideator.prompts import load_prompt
from csia.researcher.search.evaluator import Evaluator


class RLConfig(StrictModel):
    backend: Literal["mock", "hf", "tinker"] = "mock"
    model: str = "Qwen/Qwen3-30B-A3B"  # App. C.2.1 (L7116)
    group_size: int = Field(default=256, gt=1)  # 256 post-training env / 128 pre-training env (L7128–7134)
    max_output_tokens: int = Field(default=8192, gt=0)  # L7136–7138
    epochs: int = Field(default=40, gt=0)  # implied by Fig. C.1: 40 (GRPO env), 68 (nanoGPT env)
    failure_reward: float = 0.0  # L7144–7148
    learning_rate: float = Field(default=1e-5, gt=0)  # not in the thesis
    temperature: float = Field(default=1.0, gt=0)  # not in the thesis
    advantage_eps: float = Field(default=1e-6, gt=0)
    seed: int = 0
    lora_rank: int = Field(default=32, gt=0)  # tinker: not in the thesis; Tinker's default (D-RES-27)
    tinker_init_state: str | None = None  # tinker: resume from a save_state path (tinker://…)


class PolicyTrainer(Protocol):
    def sample(self, prompt: str, n: int, *, max_tokens: int, seed: int) -> list[str]: ...

    def update(
        self, prompt: str, completions: Sequence[str], advantages: Sequence[float]
    ) -> dict[str, float]: ...


def grpo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Group-normalised advantages of GRPO (Shao et al., 2024): (r − mean) / (std + eps)."""
    if not rewards:
        return []
    mu, sd = mean(rewards), pstdev(rewards)
    return [(r - mu) / (sd + eps) for r in rewards]


def rl_prompt(context: str) -> str:
    """The single RL prompt: the codebase and a request for a new idea (one idea per rollout)."""
    return load_prompt("ideas").format(context=context, n=1)


@dataclass
class EpochStats:
    epoch: int
    mean_reward: float
    max_reward: float
    completion_rate: float
    parsed_rate: float
    update: dict[str, float] = field(default_factory=dict)


async def run_rl(
    trainer: PolicyTrainer,
    evaluator: Evaluator,
    context: str,
    cfg: RLConfig,
    out_dir: str | Path,
    *,
    stop_after_epoch: int | None = None,
) -> list[EpochStats]:
    """GRPO over the ideator with execution reward; one JSONL of rollouts per epoch (resumable stats)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240 - small local file I/O between LLM calls
    prompt = rl_prompt(context)
    stats: list[EpochStats] = []
    for epoch in range(cfg.epochs):
        path = out / f"rl_epoch_{epoch:03d}.jsonl"
        if path.exists():  # finished epoch: the policy state is the backend's to restore
            recs = list(read_jsonl(path))
            stats.append(_stats(epoch, recs, {}))
            continue
        completions = trainer.sample(
            prompt, cfg.group_size, max_tokens=cfg.max_output_tokens, seed=derive_seed(cfg.seed, "rl", epoch)
        )
        parsed = [parse_ideas(c) for c in completions]
        ideas: list[Idea | None] = [got[0] if got else None for got in parsed]
        texts = [i.text for i in ideas if i is not None]
        evals = iter(await evaluator.evaluate(texts)) if texts else iter([])
        recs = []
        for c, idea in zip(completions, ideas, strict=True):
            ev = next(evals) if idea is not None else None
            ok = ev is not None and ev.ok
            reward = float(ev.value) if ok and ev is not None and ev.value is not None else cfg.failure_reward
            recs.append(
                {
                    "epoch": epoch,
                    "idea": idea.text if idea else None,
                    "parsed": idea is not None,
                    "value": ev.value if ok and ev is not None else None,
                    "reward": reward,
                    "status": ev.status if ev is not None else "no_idea",
                    "reason": ev.reason if ev is not None else "no parseable idea",
                    "completion_chars": len(c),
                }
            )
        adv = grpo_advantages([r["reward"] for r in recs], cfg.advantage_eps)
        upd = trainer.update(prompt, completions, adv)
        write_jsonl(path, recs)
        stats.append(_stats(epoch, recs, upd))
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            break
    return stats


def _stats(epoch: int, recs: Sequence[dict[str, Any]], upd: dict[str, float]) -> EpochStats:
    rewards = [float(r["reward"]) for r in recs] or [0.0]
    return EpochStats(
        epoch=epoch,
        mean_reward=mean(rewards),
        max_reward=max(rewards),
        completion_rate=sum(r["value"] is not None for r in recs) / max(1, len(recs)),
        parsed_rate=sum(bool(r["parsed"]) for r in recs) / max(1, len(recs)),
        update=upd,
    )


# --------------------------------------------------------------------------- backends
class MockPolicy:
    """Categorical policy over fixed candidate completions; REINFORCE with GRPO advantages (tests/smoke)."""

    def __init__(self, candidates: Sequence[str], *, lr: float = 0.5, seed: int = 0) -> None:
        if not candidates:
            raise ValueError("MockPolicy needs candidate completions")
        self.candidates = list(candidates)
        self.logits = [0.0] * len(candidates)
        self.lr = lr
        self.rng = random.Random(seed)
        self._last: list[int] = []

    def probs(self) -> list[float]:
        m = max(self.logits)
        e = [math.exp(x - m) for x in self.logits]
        s = sum(e)
        return [x / s for x in e]

    def sample(self, prompt: str, n: int, *, max_tokens: int, seed: int) -> list[str]:
        rng = random.Random(seed)
        self._last = rng.choices(range(len(self.candidates)), weights=self.probs(), k=n)
        return [self.candidates[i] for i in self._last]

    def update(
        self, prompt: str, completions: Sequence[str], advantages: Sequence[float]
    ) -> dict[str, float]:
        p = self.probs()
        grad = [0.0] * len(self.logits)
        for i, a in zip(self._last, advantages, strict=True):
            for j in range(len(grad)):  # ∇ log softmax = onehot − p
                grad[j] += a * ((1.0 if j == i else 0.0) - p[j])
        n = max(1, len(advantages))
        self.logits = [x + self.lr * g / n for x, g in zip(self.logits, grad, strict=True)]
        return {"entropy": -sum(q * math.log(q + 1e-12) for q in self.probs())}


class HFPolicy:
    """A local ``transformers`` causal LM updated with the GRPO policy-gradient objective (no KL)."""

    def __init__(
        self, model: Any, tokenizer: Any, *, lr: float, temperature: float = 1.0, device: str = "cpu"
    ) -> None:
        import torch

        self.torch = torch
        self.model = model.to(device)
        self.tok = tokenizer
        self.device = device
        self.temperature = temperature
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self._prompt_ids: list[int] = []
        self._samples: list[list[int]] = []

    def sample(self, prompt: str, n: int, *, max_tokens: int, seed: int) -> list[str]:
        torch = self.torch
        torch.manual_seed(seed)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        self._prompt_ids = ids[0].tolist()
        with torch.no_grad():
            out = self.model.generate(
                ids,
                do_sample=True,
                temperature=self.temperature,
                max_new_tokens=max_tokens,
                num_return_sequences=n,
                pad_token_id=self.tok.pad_token_id
                if self.tok.pad_token_id is not None
                else self.tok.eos_token_id,
            )
        self._samples = [row[ids.shape[1] :].tolist() for row in out]
        return [self.tok.decode(s, skip_special_tokens=True) for s in self._samples]

    def update(
        self, prompt: str, completions: Sequence[str], advantages: Sequence[float]
    ) -> dict[str, float]:
        torch = self.torch
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for sample, a in zip(self._samples, advantages, strict=True):
            if not sample:
                continue
            seq = torch.tensor([self._prompt_ids + sample], device=self.device)
            logits = self.model(seq).logits[:, :-1].float()
            logp = torch.log_softmax(logits / self.temperature, dim=-1)
            target = seq[:, 1:]
            tok_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)[:, len(self._prompt_ids) - 1 :]
            loss = -(a * tok_logp.mean()) / max(1, len(self._samples))
            loss.backward()
            total += float(loss.detach())
        self.opt.step()
        self.model.eval()
        return {"loss": total}


def make_policy(cfg: RLConfig, *, candidates: Sequence[str] | None = None) -> PolicyTrainer:
    if cfg.backend == "mock":
        return MockPolicy(candidates or [], seed=cfg.seed)
    if cfg.backend == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.model)
        model = AutoModelForCausalLM.from_pretrained(cfg.model)
        return HFPolicy(model, tok, lr=cfg.learning_rate, temperature=cfg.temperature)
    from csia.researcher.rl.tinker_policy import TinkerPolicy

    return TinkerPolicy(cfg)
