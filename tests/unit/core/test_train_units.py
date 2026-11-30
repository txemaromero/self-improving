import itertools
import math

import numpy as np
import pytest

from csia.core.train import (
    IGNORE_INDEX,
    MixturePlan,
    SequenceListSource,
    TrainConfig,
    build_sft_example,
    find_subsequence,
    lr_multiplier,
    mask_prefix,
    mask_through_marker,
    supervised_tokens,
)
from csia.core.train.trainer import collate


def cfg(**kw: object) -> TrainConfig:
    base: dict[str, object] = {"seq_len": 8, "batch_size": 4, "micro_batch_size": 2}
    base.update(kw)
    return TrainConfig.model_validate(base)


# ---------------------------------------------------------------- schedules
def test_warmup_then_cosine_to_min_lr() -> None:
    f = lr_multiplier("cosine", total_steps=100, warmup_steps=5, peak_lr=1e-2, min_lr=5e-5)
    assert f(0) == pytest.approx(1 / 5) and f(4) == pytest.approx(1.0)
    assert f(99) == pytest.approx(5e-5 / 1e-2)  # SBP: peak 1e-2 decaying to 5e-5 (§3.4.2)
    vals = [f(s) for s in range(5, 100)]
    assert all(a >= b for a, b in itertools.pairwise(vals))


def test_constant_and_linear_schedules() -> None:
    const = lr_multiplier("constant", total_steps=10, warmup_steps=0, peak_lr=5e-6)
    assert all(const(s) == 1.0 for s in range(10))
    lin = lr_multiplier("linear", total_steps=10, warmup_steps=0, peak_lr=1.0)
    assert lin(9) == pytest.approx(0.0) and lin(4) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        lr_multiplier("cosine", total_steps=0, warmup_steps=0, peak_lr=1.0)


def test_s1_warmup_steps_match_thesis() -> None:
    """Ap. B.4.5: 315 steps, 5% warmup = 16 steps."""
    c = cfg(schedule={"kind": "cosine", "warmup_ratio": 0.05})
    assert c.schedule.resolve_warmup(315) == 16


# ---------------------------------------------------------------- masking
def test_masks() -> None:
    assert mask_prefix([5, 6, 7, 8], 2) == [IGNORE_INDEX, IGNORE_INDEX, 7, 8]
    ids, labels = build_sft_example([1, 2], [3, 4, 5])
    assert ids == [1, 2, 3, 4, 5] and labels == [IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5]
    assert find_subsequence([1, 9, 8, 2, 9, 8], [9, 8], start=2) == 4
    # SBP: loss only on d2 in "d1 <sep> d2"
    assert mask_through_marker([1, 2, 77, 78, 3, 4], [77, 78]) == [IGNORE_INDEX] * 4 + [3, 4]
    assert mask_through_marker([1, 77, 3], [77], include_marker=False) == [IGNORE_INDEX, 77, 3]
    with pytest.raises(ValueError):
        mask_through_marker([1, 2, 3], [9])


def test_sequence_source_pads_and_masks() -> None:
    src = SequenceListSource("s", [([1, 2, 3], [IGNORE_INDEX, 2, 3])], seq_len=5, pad_id=0)
    ex = src.example(0)
    assert ex["input_ids"].tolist() == [1, 2, 3, 0, 0]
    assert ex["labels"].tolist() == [IGNORE_INDEX, 2, 3, IGNORE_INDEX, IGNORE_INDEX]
    assert ex["attention_mask"].tolist() == [1, 1, 1, 0, 0]
    batch = collate([ex, ex])
    assert supervised_tokens(batch["labels"]) == 2 * 2  # positions 1..2 after the shift


# ---------------------------------------------------------------- mixture plan
def test_replay_coin_frequency_is_about_ten_percent() -> None:
    """Ap. A.2: with probability 0.1 a whole batch comes from RedPajama."""
    plan = MixturePlan(
        cfg(mixture={"entigraph": 0.9, "redpajama": 0.1}, budget={"kind": "steps", "value": 20_000}),
        {"entigraph": 1000, "redpajama": 1000},
    )
    frac = plan.source_fraction()["redpajama"]
    assert abs(frac - 0.1) < 0.01
    # every batch is homogeneous
    for s in range(50):
        names = {n for n, _ in plan.step(s).items}
        assert len(names) == 1


def test_epoch_budget_covers_the_source_exactly() -> None:
    plan = MixturePlan(
        cfg(mixture={"a": 0.9, "b": 0.1}, budget={"kind": "epochs", "value": 2, "source": "a"}),
        {"a": 40, "b": 1000},
    )
    drawn = plan.examples_drawn(plan.total_steps)
    assert drawn["a"] >= 80 and drawn["a"] - 80 < 4  # stops in the batch that completes epoch 2
    seen = [i for s in range(plan.total_steps) for n, i in plan.step(s).items if n == "a"]
    first_epoch, second_epoch = seen[:40], seen[40:80]
    assert sorted(first_epoch) == list(range(40)) and sorted(second_epoch) == list(range(40))
    assert first_epoch != second_epoch  # reshuffled each epoch


def test_token_budget_rounds_up_to_whole_steps() -> None:
    plan = MixturePlan(cfg(budget={"kind": "tokens", "value": 100}), {"a": 10})
    assert plan.total_steps == math.ceil(100 / (4 * 8)) and plan.total_tokens >= 100


def test_per_example_mixing_and_determinism() -> None:
    c = cfg(mixing="per_example", mixture={"a": 0.5, "b": 0.5}, budget={"kind": "steps", "value": 200})
    p1, p2 = MixturePlan(c, {"a": 7, "b": 9}), MixturePlan(c, {"a": 7, "b": 9})
    assert [p1.step(s) for s in range(200)] == [p2.step(s) for s in range(200)]
    mixed = sum(len({n for n, _ in p1.step(s).items}) > 1 for s in range(200))
    assert mixed > 100  # most batches contain both sources


def test_plan_validation_errors() -> None:
    with pytest.raises(ValueError):
        MixturePlan(cfg(), {"a": 10, "b": 10})  # several sources need weights
    with pytest.raises(ValueError):
        MixturePlan(cfg(mixture={"zzz": 1.0}), {"a": 10})
    with pytest.raises(ValueError):
        TrainConfig.model_validate({"batch_size": 5, "micro_batch_size": 2})
    with pytest.raises(ValueError):
        TrainConfig.model_validate({"budget": {"kind": "epochs", "value": 1}})


def test_resume_offsets_are_consistent() -> None:
    plan = MixturePlan(
        cfg(mixture={"a": 0.7, "b": 0.3}, budget={"kind": "steps", "value": 30}), {"a": 5, "b": 6}
    )
    counts = {"a": 0, "b": 0}
    for s in range(30):
        assert plan.examples_drawn(s) == counts
        for n, _ in plan.step(s).items:
            counts[n] += 1
    epochs = plan.epochs_seen(30)
    assert np.isclose(epochs["a"], counts["a"] / 5) and np.isclose(epochs["b"], counts["b"] / 6)
