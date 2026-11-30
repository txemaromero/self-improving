"""Compute-matched streams (§3.4.2): identical tokens across arms, synthetic documents never repeated."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from csia.core.data import PackedDataset, pack_documents
from csia.core.train import TrainConfig
from csia.sbp.model.llama_qknorm import ArchConfig, build_model
from csia.sbp.train.compute_matched import REAL, SYNTHETIC, CorpusMixture, MixtureConfig, arm_budgets
from csia.sbp.train.pretrain import run_pretrain


def _tiny_arch(vocab: int, context: int) -> ArchConfig:
    return ArchConfig(
        size="custom", layers=1, d_model=32, heads=2, kv_heads=1, d_ffn=64, vocab_size=vocab, context=context
    )


def _plan(budget: int, synth: int, real_blocks: int, synth_blocks: int, *, seq: int = 8, batch: int = 4):
    return CorpusMixture(
        MixtureConfig(budget_tokens=budget, synth_tokens=synth),
        real_blocks=real_blocks,
        synth_blocks=synth_blocks,
        seq_len=seq,
        batch_size=batch,
        seed=0,
    )


def _drain(plan: CorpusMixture) -> list[tuple[str, int]]:
    return [item for s in range(plan.total_steps) for item in plan.step(s).items]


def test_arms_see_identical_tokens_and_no_synthetic_repeat() -> None:
    budget = 8 * 4 * 50  # 50 steps of 4 × 8 tokens
    baseline = _plan(budget, 0, real_blocks=10, synth_blocks=0)
    oracle = _plan(budget, 0, real_blocks=200, synth_blocks=0)
    sbp = _plan(budget, 8 * 75, real_blocks=10, synth_blocks=90)
    assert baseline.total_tokens == oracle.total_tokens == sbp.total_tokens == budget
    items = _drain(sbp)
    syn = [i for n, i in items if n == SYNTHETIC]
    real = [i for n, i in items if n == REAL]
    assert len(syn) == 75 and len(set(syn)) == 75  # never repeated (§3.4.2)
    assert len(real) == 200 - 75
    counts = Counter(real)  # real data consumed in epochs: counts differ by at most one
    assert max(counts.values()) - min(counts.values()) <= 1 and len(counts) == 10
    assert sbp.summary().real_repetitions == pytest.approx(12.5)
    assert Counter(i for _, i in _drain(oracle)) == Counter(range(200))  # oracle: one pass, all unique


def test_paper_200b_scale_numbers() -> None:
    """75B synthetic in a 200B budget = 37.5 %; D_pretrain (10B) repeated 12.5× (§3.4.2)."""
    seq, batch = 4096, 2048
    plan = CorpusMixture(
        MixtureConfig(budget_tokens=200_000_000_000, synth_tokens=75_000_000_000),
        real_blocks=10_000_000_000 // seq,
        synth_blocks=75_000_000_000 // seq + 10,
        seq_len=seq,
        batch_size=batch,
    )
    s = plan.summary()
    assert s.tokens_per_step == 8_388_608  # "8M tokens per step"
    assert s.steps == 200_000_000_000 // 8_388_608
    assert s.synthetic_fraction == pytest.approx(0.375, abs=1e-3)
    assert s.real_repetitions == pytest.approx(12.5, abs=0.01)
    baseline = CorpusMixture(
        arm_budgets("baseline", budget_tokens=200_000_000_000),
        real_blocks=10**10 // seq,
        seq_len=seq,
        batch_size=batch,
    )
    assert baseline.summary().real_repetitions == pytest.approx(20.0, abs=0.01)  # "repeat … 20 times"
    last = plan.step(plan.total_steps - 1)  # O(1) access to any step
    assert len(last.items) == batch


def test_synthetic_spread_and_resume_determinism() -> None:
    plan = _plan(8 * 4 * 40, 8 * 60, real_blocks=7, synth_blocks=60)
    per_step = [sum(n == SYNTHETIC for n, _ in plan.step(s).items) for s in range(plan.total_steps)]
    assert sum(per_step) == 60 and max(per_step) - min(per_step) <= 1  # evenly spread
    again = _plan(8 * 4 * 40, 8 * 60, real_blocks=7, synth_blocks=60)
    assert [again.step(s) for s in (0, 17, 39)] == [plan.step(s) for s in (0, 17, 39)]
    assert plan.epochs_seen(plan.total_steps)[SYNTHETIC] == pytest.approx(1.0)


def test_mixture_rejects_too_little_synthetic_data() -> None:
    with pytest.raises(ValueError, match="never repeated"):
        _plan(8 * 4 * 10, 8 * 30, real_blocks=5, synth_blocks=20)
    with pytest.raises(ValueError, match="cannot exceed"):
        MixtureConfig(budget_tokens=10, synth_tokens=20)


def test_run_pretrain_uses_the_plan(tmp_path: Path, tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    vocab = len(tiny_tokenizer)
    pack_documents(
        [rng.integers(3, vocab, 40).tolist() for _ in range(6)], tmp_path / "real", vocab_size=vocab
    )
    pack_documents(
        [rng.integers(3, vocab, 40).tolist() for _ in range(6)], tmp_path / "syn", vocab_size=vocab
    )
    cfg = TrainConfig(seq_len=16, batch_size=4, micro_batch_size=2, budget={"kind": "steps", "value": 1})
    model = build_model(_tiny_arch(vocab, 16))
    mix = MixtureConfig(budget_tokens=16 * 4 * 5, synth_tokens=16 * 6)
    result, summary = run_pretrain(
        model,
        tiny_tokenizer,
        "sbp",
        mix,
        cfg,
        tmp_path / "real",
        tmp_path / "out",
        synthetic_bin=tmp_path / "syn",
        d_pretrain_hash="abc",
    )
    assert result.steps == 5 and result.tokens_seen == 16 * 4 * 5  # the plan, not budget.value, decides
    assert result.tokens_by_source[SYNTHETIC] == 16 * 6
    assert summary["synthetic_examples"] == 6
    assert (Path(result.final_dir) / "sbp_provenance.json").exists()
    assert PackedDataset(tmp_path / "real").n_docs == 6
