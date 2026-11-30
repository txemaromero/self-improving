"""Reusable causal-LM trainer on top of ``accelerate`` (docs/ARCHITECTURE.md §3.6).

Features: per-batch source mixing (replay), configurable loss masks (via labels = -100), budgets in
steps / tokens seen / epochs of a source, warmup + cosine/linear/constant schedules, bf16, gradient
checkpointing, FSDP/DDP through ``accelerate launch``, and exactly resumable checkpoints.

Gradient accumulation is explicit: the global batch of a step is split across processes and then into
micro-batches; each micro-batch loss is weighted by its share of supervised tokens, so the update
equals the token-mean loss over the whole (per-process) batch.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator, PartialState

from csia.core.logging import MetricsLogger
from csia.core.repro import seed_everything
from csia.core.train.config import TrainConfig
from csia.core.train.masking import IGNORE_INDEX
from csia.core.train.schedule import lr_multiplier
from csia.core.train.sources import Example, MixturePlan, StepPlanner, TrainSource

log = logging.getLogger(__name__)

STATE_FILE = "trainer_state.json"


@dataclass
class TrainResult:
    steps: int
    total_steps: int
    tokens_seen: int
    tokens_by_source: dict[str, int]
    losses: list[tuple[int, float]] = field(default_factory=list)
    wall_time_s: float = 0.0
    tokens_per_s: float = 0.0
    final_dir: str | None = None
    interrupted: bool = False

    @property
    def final_loss(self) -> float:
        return self.losses[-1][1] if self.losses else math.nan


def collate(examples: Sequence[Example]) -> dict[str, torch.Tensor]:
    return {
        k: torch.from_numpy(np.stack([e[k] for e in examples]))
        for k in ("input_ids", "labels", "attention_mask")
    }


def supervised_tokens(labels: torch.Tensor) -> int:
    """Number of positions that contribute to the causal LM loss (labels are shifted by one)."""
    return int((labels[:, 1:] != IGNORE_INDEX).sum().item())


def _param_groups(
    model: torch.nn.Module, weight_decay: float, no_decay_norm_and_bias: bool
) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if no_decay_norm_and_bias and (p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        cfg: TrainConfig,
        sources: Mapping[str, TrainSource],
        output_dir: str | Path,
        *,
        tokenizer: Any = None,
        logger: MetricsLogger | None = None,
        plan: StepPlanner | None = None,
    ) -> None:
        self.cfg = cfg
        self.sources = dict(sources)
        self.output_dir = Path(output_dir)
        self.tokenizer = tokenizer
        self.plan: StepPlanner = (
            plan if plan is not None else MixturePlan(cfg, {n: len(s) for n, s in self.sources.items()})
        )
        unknown = set(self.plan.names) - set(self.sources)
        if unknown:
            raise ValueError(f"plan refers to sources that were not given: {sorted(unknown)}")
        state = PartialState()
        self.world = state.num_processes
        per_proc, rem = divmod(cfg.batch_size, self.world)
        if rem or per_proc % cfg.micro_batch_size:
            raise ValueError(
                f"batch_size={cfg.batch_size} must split evenly into {self.world} processes × "
                f"micro_batch_size={cfg.micro_batch_size}"
            )
        self.per_proc = per_proc
        mixed = {"fp32": "no", "bf16": "bf16", "fp16": "fp16"}[cfg.precision]
        self.accelerator = Accelerator(mixed_precision=mixed)
        self.logger = logger
        seed_everything(cfg.seed)
        enable_ckpt = getattr(model, "gradient_checkpointing_enable", None)
        if cfg.grad_checkpointing and callable(enable_ckpt):
            enable_ckpt()
            model_config = getattr(model, "config", None)
            if model_config is not None:
                model_config.use_cache = False
        self.model = model

    # ------------------------------------------------------------------ checkpoints
    @property
    def ckpt_root(self) -> Path:
        return self.output_dir / "checkpoints"

    def latest_checkpoint(self) -> Path | None:
        if not self.ckpt_root.exists():
            return None
        done = [p for p in self.ckpt_root.glob("step_*") if (p / STATE_FILE).exists()]
        return max(done, key=lambda p: int(p.name.split("_")[1])) if done else None

    def _save_checkpoint(self, step: int, tokens_seen: int, tokens_by_source: dict[str, int]) -> Path:
        path = self.ckpt_root / f"step_{step:08d}"
        self.accelerator.save_state(str(path))
        if self.accelerator.is_main_process:
            state = {"step": step, "tokens_seen": tokens_seen, "tokens_by_source": tokens_by_source}
            (path / STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")
            ckpts = sorted(
                (p for p in self.ckpt_root.glob("step_*") if (p / STATE_FILE).exists()),
                key=lambda p: int(p.name.split("_")[1]),
            )
            for old in ckpts[: -self.cfg.keep_checkpoints]:
                shutil.rmtree(old, ignore_errors=True)
        self.accelerator.wait_for_everyone()
        return path

    # ------------------------------------------------------------------ training
    def train(self, *, resume: bool = True, stop_at_step: int | None = None) -> TrainResult:
        """Run the plan. ``stop_at_step`` simulates an interruption (a checkpoint is written there)."""
        cfg, acc, plan = self.cfg, self.accelerator, self.plan
        total = plan.total_steps
        optimizer = torch.optim.AdamW(
            _param_groups(self.model, cfg.optim.weight_decay, cfg.optim.no_decay_norm_and_bias),
            lr=cfg.optim.lr,
            betas=cfg.optim.betas,
            eps=cfg.optim.eps,
        )
        warmup = cfg.schedule.resolve_warmup(total)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_multiplier(
                cfg.schedule.kind,
                total_steps=total,
                warmup_steps=warmup,
                peak_lr=cfg.optim.lr,
                min_lr=cfg.schedule.min_lr,
            ),
        )
        model, optimizer = acc.prepare(self.model, optimizer)
        acc.register_for_checkpointing(scheduler)

        start_step, tokens_seen = 0, 0
        tokens_by_source = dict.fromkeys(plan.names, 0)
        ckpt = self.latest_checkpoint() if resume else None
        if ckpt is not None:
            acc.load_state(str(ckpt))
            state = json.loads((ckpt / STATE_FILE).read_text(encoding="utf-8"))
            start_step = int(state["step"])
            tokens_seen = int(state["tokens_seen"])
            tokens_by_source = {k: int(v) for k, v in state["tokens_by_source"].items()}
            log.info("resumed from %s (step %d/%d)", ckpt, start_step, total)

        model.train()
        result = TrainResult(
            steps=start_step, total_steps=total, tokens_seen=tokens_seen, tokens_by_source=tokens_by_source
        )
        rank = acc.process_index
        n_micro = self.per_proc // cfg.micro_batch_size
        t0 = time.time()
        tokens_this_run = 0
        last_step = start_step
        for step in range(start_step, total):
            if stop_at_step is not None and step >= stop_at_step:
                self._save_checkpoint(step, tokens_seen, tokens_by_source)
                result.interrupted = True
                break
            draw = plan.step(step)
            local = draw.items[rank * self.per_proc : (rank + 1) * self.per_proc]
            examples = [(n, self.sources[n].example(i)) for n, i in local]
            src_tokens = np.zeros(len(plan.names), dtype=np.int64)
            for n, ex in examples:
                src_tokens[plan.names.index(n)] += int(ex["attention_mask"].sum())
            mb_size = cfg.micro_batch_size
            batches = [
                collate([ex for _, ex in examples[i * mb_size : (i + 1) * mb_size]]) for i in range(n_micro)
            ]
            sup = [supervised_tokens(b["labels"]) for b in batches]
            sup_total = sum(sup)
            step_loss = 0.0
            for j, (batch, n_sup) in enumerate(zip(batches, sup, strict=True)):
                if n_sup == 0:
                    continue
                sync_ctx = acc.no_sync(model) if j < n_micro - 1 else contextlib.nullcontext()
                with sync_ctx:
                    out = model(
                        input_ids=batch["input_ids"].to(acc.device),
                        attention_mask=batch["attention_mask"].to(acc.device),
                        labels=batch["labels"].to(acc.device),
                    )
                    weight = n_sup / sup_total
                    acc.backward(out.loss * weight)
                step_loss += float(out.loss.detach().float().item()) * weight
            if cfg.optim.grad_clip is not None:
                acc.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            # accounting: non-padding input tokens of the global batch, per source
            if self.world > 1:
                src_tokens = (
                    acc.reduce(torch.from_numpy(src_tokens).to(acc.device), reduction="sum").cpu().numpy()
                )
            step_tokens = int(src_tokens.sum())
            tokens_seen += step_tokens
            tokens_this_run += step_tokens
            for k, n in enumerate(plan.names):
                tokens_by_source[n] += int(src_tokens[k])
            if self.world > 1:
                step_loss = float(
                    acc.reduce(torch.tensor(step_loss, device=acc.device), reduction="mean").item()
                )
            result.losses.append((step, step_loss))
            last_step = step + 1

            if (
                acc.is_main_process
                and self.logger is not None
                and (step % cfg.log_every == 0 or step == total - 1)
            ):
                elapsed = max(time.time() - t0, 1e-9)
                self.logger.log(
                    {
                        "loss": step_loss,
                        "lr": scheduler.get_last_lr()[0],
                        "tokens_seen": tokens_seen,
                        "tokens_per_s": tokens_this_run / elapsed,
                        **{f"epochs/{k}": round(v, 4) for k, v in plan.epochs_seen(step + 1).items()},
                    },
                    step=step,
                )
            if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0 and step + 1 < total:
                self._save_checkpoint(step + 1, tokens_seen, tokens_by_source)
            if cfg.snapshot_every and (step + 1) % cfg.snapshot_every == 0 and step + 1 < total:
                self._export(model, self.snapshot_dir(step + 1), tokens_seen=tokens_seen)

        result.steps = last_step if not result.interrupted else min(last_step, stop_at_step or last_step)
        result.tokens_seen = tokens_seen
        result.tokens_by_source = tokens_by_source
        result.wall_time_s = time.time() - t0
        result.tokens_per_s = tokens_this_run / max(result.wall_time_s, 1e-9)
        if not result.interrupted:
            result.final_dir = str(self.save_final(model))
        return result

    def snapshot_dir(self, step: int) -> Path:
        return self.output_dir / "snapshots" / f"step-{step:07d}"

    def snapshots(self) -> list[Path]:
        root = self.output_dir / "snapshots"
        return sorted(root.glob("step-*")) if root.exists() else []

    def save_final(self, model: torch.nn.Module) -> Path:
        return self._export(model, self.output_dir / "final")

    def _export(self, model: torch.nn.Module, out: Path, *, tokens_seen: int | None = None) -> Path:
        acc = self.accelerator
        acc.wait_for_everyone()
        unwrapped = acc.unwrap_model(model)
        if acc.is_main_process:
            out.mkdir(parents=True, exist_ok=True)
            state_dict = acc.get_state_dict(model)
            unwrapped.save_pretrained(str(out), state_dict=state_dict)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(str(out))
            if tokens_seen is not None:
                (out / "snapshot.json").write_text(json.dumps({"tokens_seen": tokens_seen}), encoding="utf-8")
        acc.wait_for_everyone()
        return out
