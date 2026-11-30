"""Training sources and the deterministic mixture planner.

A *source* yields fixed-length examples ``{"input_ids", "labels", "attention_mask"}``; ``labels`` uses
-100 for masked or padded positions. The :class:`MixturePlan` decides, for every optimizer step, which
examples of which source form the batch. It is a pure function of (config, source sizes, seed), so

* the exact number of steps is known before training starts (needed by the LR schedule), and
* resuming only needs the step number.

Mixing modes:

* ``per_batch_coin`` — each batch comes entirely from one source chosen with the mixture probabilities.
  EntiGraph replay (Ap. A.2): "for each training batch, we flip a biased coin such that with 10%
  probability we load RedPajama data instead of EntiGraph synthetic data".
* ``per_example`` — each example picks its source independently.

Each source is consumed in epochs; the order inside an epoch is a seeded permutation
(``derive_seed(seed, source, epoch)``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from csia.core.data.packing import PackedDataset
from csia.core.repro import derive_seed
from csia.core.train.config import TrainConfig
from csia.core.train.masking import IGNORE_INDEX

Example = dict[str, npt.NDArray[np.int64]]


class TrainSource(Protocol):
    name: str

    def __len__(self) -> int:
        """Examples per epoch."""
        ...

    def example(self, index: int) -> Example: ...


class PackedBlockSource:
    """Non-overlapping ``seq_len`` blocks of a packed token stream (standard (continued) pretraining)."""

    def __init__(self, name: str, data: PackedDataset, seq_len: int) -> None:
        self.name = name
        self.data = data
        self.seq_len = seq_len
        if data.num_blocks(seq_len) == 0:
            raise ValueError(f"source {name!r} has fewer than seq_len={seq_len} tokens")

    def __len__(self) -> int:
        return self.data.num_blocks(self.seq_len)

    def example(self, index: int) -> Example:
        ids = self.data.block(index, self.seq_len)
        return {"input_ids": ids, "labels": ids.copy(), "attention_mask": np.ones_like(ids)}


class SequenceListSource:
    """Variable-length (input_ids, labels) pairs, right-padded or truncated to ``seq_len``."""

    def __init__(
        self,
        name: str,
        sequences: Sequence[tuple[Sequence[int], Sequence[int]]],
        seq_len: int,
        pad_id: int,
        *,
        truncate: bool = True,
    ) -> None:
        if not sequences:
            raise ValueError(f"source {name!r} is empty")
        self.name = name
        self.sequences = sequences
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.truncate = truncate

    def __len__(self) -> int:
        return len(self.sequences)

    def example(self, index: int) -> Example:
        ids, labels = self.sequences[index]
        if len(ids) != len(labels):
            raise ValueError("input_ids and labels must have the same length")
        if len(ids) > self.seq_len:
            if not self.truncate:
                raise ValueError(f"sequence of length {len(ids)} exceeds seq_len={self.seq_len}")
            ids, labels = ids[: self.seq_len], labels[: self.seq_len]
        pad = self.seq_len - len(ids)
        out_ids = np.full(self.seq_len, self.pad_id, dtype=np.int64)
        out_labels = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)
        mask = np.zeros(self.seq_len, dtype=np.int64)
        out_ids[: len(ids)] = ids
        out_labels[: len(labels)] = labels
        mask[: self.seq_len - pad] = 1
        return {"input_ids": out_ids, "labels": out_labels, "attention_mask": mask}


@dataclass(frozen=True)
class StepDraw:
    """Examples of one optimizer step: ``(source_name, example_index)`` pairs."""

    items: tuple[tuple[str, int], ...]


class StepPlanner(Protocol):
    """What :class:`~csia.core.train.trainer.Trainer` needs from a plan.

    :class:`MixturePlan` is the default; modules can pass their own planner (e.g. the compute-matched
    stream of SBP, §3.4.2) as long as it is a pure function of the step number (exact resume).
    """

    names: list[str]

    @property
    def total_steps(self) -> int: ...

    def step(self, step: int) -> StepDraw: ...

    def epochs_seen(self, step: int) -> dict[str, float]: ...


class MixturePlan:
    def __init__(self, cfg: TrainConfig, source_sizes: Mapping[str, int]) -> None:
        names = sorted(source_sizes)
        if not names:
            raise ValueError("at least one training source is required")
        weights = {n: float(cfg.mixture.get(n, 0.0)) for n in names}
        if not cfg.mixture:
            if len(names) > 1:
                raise ValueError("train.mixture must give weights when there are several sources")
            weights = {names[0]: 1.0}
        unknown = set(cfg.mixture) - set(names)
        if unknown:
            raise ValueError(f"mixture refers to unknown sources: {sorted(unknown)}")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("mixture weights sum to zero")
        self.names = [n for n in names if weights[n] > 0]
        self.probs = np.array([weights[n] / total for n in self.names])
        self.sizes = {n: int(source_sizes[n]) for n in self.names}
        self.cfg = cfg
        self.batch_size = cfg.batch_size
        self.tokens_per_step = cfg.batch_size * cfg.seq_len
        self._choices = self._plan_choices()
        self._perm_cache: dict[tuple[str, int], npt.NDArray[np.int64]] = {}
        # cumulative example counts per source before each step (for O(1) resume)
        per_step = self._per_step_counts()
        self._cum = np.vstack([np.zeros(len(self.names), dtype=np.int64), np.cumsum(per_step, axis=0)])

    # ------------------------------------------------------------------ planning
    def _draw_unit(self, rng: np.random.Generator, n: int) -> npt.NDArray[np.int64]:
        return rng.choice(len(self.names), size=n, p=self.probs).astype(np.int64)

    def _plan_choices(self) -> npt.NDArray[np.int64]:
        """Source index per step (per_batch_coin) or per example (per_example), shape (steps, k)."""
        cfg = self.cfg
        rng = np.random.default_rng(derive_seed(cfg.seed, "mixture-plan"))
        k = 1 if cfg.mixing == "per_batch_coin" else self.batch_size
        budget = cfg.budget
        if budget.kind == "steps":
            return self._draw_unit(rng, int(budget.value) * k).reshape(-1, k)
        if budget.kind == "tokens":
            steps = math.ceil(budget.value / self.tokens_per_step)
            return self._draw_unit(rng, steps * k).reshape(-1, k)
        # epochs of one source: simulate until that source has been fully seen `value` times
        assert budget.source is not None
        if budget.source not in self.names:
            raise ValueError(f"budget.source {budget.source!r} is not an active mixture source")
        target_idx = self.names.index(budget.source)
        target = math.ceil(budget.value * self.sizes[budget.source])
        per_example = self.batch_size if k == 1 else 1
        chunks: list[npt.NDArray[np.int64]] = []
        seen = 0
        while seen < target:
            block = self._draw_unit(rng, 4096 * k).reshape(-1, k)
            for row in block:
                chunks.append(row)
                seen += int(np.sum(row == target_idx)) * per_example
                if seen >= target:
                    break
        return np.vstack(chunks)

    def _per_step_counts(self) -> npt.NDArray[np.int64]:
        n = len(self.names)
        if self.cfg.mixing == "per_batch_coin":
            counts = np.zeros((len(self._choices), n), dtype=np.int64)
            counts[np.arange(len(self._choices)), self._choices[:, 0]] = self.batch_size
            return counts
        return np.stack([np.bincount(row, minlength=n) for row in self._choices]).astype(np.int64)

    # ------------------------------------------------------------------ queries
    @property
    def total_steps(self) -> int:
        return len(self._choices)

    @property
    def total_tokens(self) -> int:
        return self.total_steps * self.tokens_per_step

    def examples_drawn(self, step: int) -> dict[str, int]:
        """Examples drawn from each source in steps ``[0, step)``."""
        return {n: int(self._cum[step, i]) for i, n in enumerate(self.names)}

    def epochs_seen(self, step: int) -> dict[str, float]:
        return {n: c / self.sizes[n] for n, c in self.examples_drawn(step).items()}

    def source_fraction(self) -> dict[str, float]:
        """Empirical fraction of examples per source over the whole plan."""
        final = self._cum[-1]
        return {n: float(final[i] / max(1, final.sum())) for i, n in enumerate(self.names)}

    def _perm(self, name: str, epoch: int) -> npt.NDArray[np.int64]:
        key = (name, epoch)
        if key not in self._perm_cache:
            if len(self._perm_cache) > 16:
                self._perm_cache.clear()
            rng = np.random.default_rng(derive_seed(self.cfg.seed, "epoch-order", name, epoch))
            self._perm_cache[key] = rng.permutation(self.sizes[name]).astype(np.int64)
        return self._perm_cache[key]

    def _index(self, name: str, k: int) -> int:
        size = self.sizes[name]
        return int(self._perm(name, k // size)[k % size])

    def step(self, step: int) -> StepDraw:
        if not 0 <= step < self.total_steps:
            raise IndexError(step)
        offsets = dict(self.examples_drawn(step))
        items: list[tuple[str, int]] = []
        if self.cfg.mixing == "per_batch_coin":
            name = self.names[int(self._choices[step, 0])]
            for j in range(self.batch_size):
                items.append((name, self._index(name, offsets[name] + j)))
        else:
            for src in self._choices[step]:
                name = self.names[int(src)]
                items.append((name, self._index(name, offsets[name])))
                offsets[name] += 1
        return StepDraw(tuple(items))
