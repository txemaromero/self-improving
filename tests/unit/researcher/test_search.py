"""Ideator, Algorithm 1, best-of-N, metrics, classifier and RL with MockLLM and a fake evaluator."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

import csia.researcher.mock  # noqa: F401 - registers the researcher responders
from csia.core.config.schema import LLMConfig
from csia.core.eval import load_references
from csia.core.llm import LLMClient
from csia.researcher.analysis.classify import category_table, classify_ideas, parse_category
from csia.researcher.env.base import build_context, load_env
from csia.researcher.ideator import Ideator, IdeatorConfig, Scored, parse_ideas, subsample_to_context
from csia.researcher.ideator.parse import Idea
from csia.researcher.rl import MockPolicy, RLConfig, grpo_advantages, run_rl
from csia.researcher.search import (
    Evaluation,
    ScheduleConfig,
    SearchConfig,
    SearchStore,
    best_of_n,
    budget_curve,
    evolutionary_search,
    exploitation_rate,
    per_epoch,
    split_batch,
    summarize,
)

REFS = Path(__file__).resolve().parents[3] / "src" / "csia" / "researcher" / "references.yaml"


def _client() -> LLMClient:
    return LLMClient.from_config(LLMConfig(backend="mock", retry_initial_s=0, retry_max_s=0, cache_dir=None))


class FakeEvaluator:
    """value = 0.35 + 0.05 per launcher flag; JAX ideas fail; records every batch it receives."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    async def evaluate(self, ideas: Sequence[str]) -> list[Evaluation]:
        self.batches.append(list(ideas))
        out = []
        for i in ideas:
            if "jax" in i.lower():
                out.append(Evaluation(None, status="failed", reason="run_failed"))
            else:
                v = 0.35 + 0.05 * len(re.findall(r"--\w+", i.split("[Code Changes]")[-1]))
                out.append(Evaluation(v, metric=v))
        return out


# --------------------------------------------------------------------------- parsing and ideator
def test_parse_ideas_drops_thinking_and_markup() -> None:
    text = (
        "<think>[Experiment] not an idea, inside the trace [Code Changes] no</think>\nPreamble.\n"
        "**Idea 1:**\n**[Experiment]** Use a larger learning rate.\n**[Code Changes]** In run.sh set --lr 0.2.\n\n"
        "2. [Experiment]: Train longer.\n[Code Changes]: In run.sh set --epochs 60.\n\n"
        "[Experiment] Missing code changes.\n"
    )
    ideas = parse_ideas(text)
    assert [i.experiment for i in ideas] == ["Use a larger learning rate.", "Train longer."]
    assert ideas[0].text == "[Experiment] Use a larger learning rate.\n[Code Changes] In run.sh set --lr 0.2."


def test_ideator_samples_distinct_ideas_in_calls_of_ten() -> None:
    env = load_env("toy")
    ideator = Ideator(_client(), IdeatorConfig(ideas_per_call=10))
    ideas = asyncio.run(ideator.sample_ideas(build_context(env), 23, salt="t"))
    assert len(ideas) == 23 and len({i.key() for i in ideas}) == 23
    assert ideator.client.summary()["requests"] >= 3  # ⌈23/10⌉ calls at least


def test_subsample_to_context_respects_budget() -> None:
    import random

    items = [Scored(Idea(f"idea number {k} " * 20, "change"), 0.5) for k in range(50)]
    picked = subsample_to_context(items, 500, rng=random.Random(0))
    assert 0 < len(picked) < 50
    assert len({id(p) for p in picked}) == len(picked)


# --------------------------------------------------------------------------- schedule
def test_schedules_and_split() -> None:
    stepped = ScheduleConfig()
    assert [exploitation_rate(stepped, t, 9) for t in range(1, 10)] == [50, 60, 60, 70, 70, 80, 80, 80, 80]
    lin = ScheduleConfig(kind="linear", a_max=90)
    assert exploitation_rate(lin, 1, 9) == 50 and exploitation_rate(lin, 9, 9) == 90
    cos = ScheduleConfig(kind="cosine", a_max=90)
    assert exploitation_rate(cos, 1, 9) == pytest.approx(50) and exploitation_rate(
        cos, 9, 9
    ) == pytest.approx(90)
    assert split_batch(50, 50, have_positives=True) == (25, 25)
    assert split_batch(55, 11, have_positives=True) == (6, 5)  # ⌊6.05⌋ (Algorithm 1, line 7)
    assert split_batch(80, 50, have_positives=False) == (0, 50)  # empty D⁺ → all exploration (D-RES-3)
    with pytest.raises(ValueError):
        ScheduleConfig(a1=60, a_max=50)


# --------------------------------------------------------------------------- Algorithm 1
def _search(tmp_path: Path, *, beta: float, stop: int | None = None, batches: int = 4) -> tuple:
    env = load_env("toy")
    ideator = Ideator(_client(), IdeatorConfig(ideas_per_call=5), seed=1)
    ev = FakeEvaluator()
    cfg = SearchConfig(batch_size=10, num_batches=batches)
    res = asyncio.run(
        evolutionary_search(
            ideator, ev, build_context(env), cfg, SearchStore(tmp_path), beta=beta, stop_after_epoch=stop
        )
    )
    return res, ev


def test_algorithm1_exploit_explore_split_follows_schedule(tmp_path: Path) -> None:
    res, ev = _search(tmp_path, beta=0.35)
    assert [len(b) for b in ev.batches] == [10, 10, 10, 10]  # N per epoch, num_batches incl. D_0
    rows = per_epoch(res.records)
    assert rows[0]["initial"] == 10
    for row, a in zip(rows[1:], [50, 60, 60], strict=True):  # a(t) = min(50 + 10⌊t/2⌋, 80)
        assert row["a"] == a
        assert row["exploit"] == int(a / 100 * 10) and row["explore"] == 10 - row["exploit"]
    assert all(r["value"] is None for r in res.records if "jax" in r["idea"].lower())
    assert res.best is not None and res.best["value"] >= max(r["value"] or 0 for r in res.records)


def test_algorithm1_without_positives_explores_everything(tmp_path: Path) -> None:
    res, _ = _search(tmp_path, beta=10.0, batches=3)  # nothing beats β
    rows = per_epoch(res.records)
    assert all(r["exploit"] == 0 and r["explore"] == 10 for r in rows[1:])


def test_algorithm1_resumes_after_interruption(tmp_path: Path) -> None:
    first, ev1 = _search(tmp_path, beta=0.35, stop=1)
    assert first.interrupted and len(ev1.batches) == 2
    second, ev2 = _search(tmp_path, beta=0.35)
    assert len(ev2.batches) == 2  # epochs 0–1 are loaded, only 2–3 run
    assert [r["idea"] for r in second.records[:20]] == [r["idea"] for r in first.records]
    (tmp_path / "epoch_003.jsonl").unlink()  # epoch 3 interrupted after its ideas were saved
    _, ev3 = _search(tmp_path, beta=0.35)
    assert len(ev3.batches) == 1 and ev3.batches[0] == [r["idea"] for r in second.records[30:]]


def test_stop_after_epoch_never_computes_past_it_on_resume(tmp_path: Path) -> None:
    # Regression: with epochs 0–1 stored, stop_after_epoch=1 used to compute epoch 2 before stopping.
    _search(tmp_path, beta=0.35, stop=1)
    again, ev = _search(tmp_path, beta=0.35, stop=1)
    assert again.interrupted and ev.batches == [] and not (tmp_path / "epoch_002.ideas.jsonl").exists()
    last, ev_last = _search(tmp_path, beta=0.35, stop=3)  # stopping at the last epoch is a normal finish
    assert not last.interrupted and len(ev_last.batches) == 2


def test_best_of_n_budget_curve(tmp_path: Path) -> None:
    env = load_env("toy")
    ideator = Ideator(_client(), IdeatorConfig(ideas_per_call=10))
    recs = asyncio.run(best_of_n(ideator, FakeEvaluator(), build_context(env), 30, SearchStore(tmp_path)))
    curve = budget_curve(recs, [10, 20, 30])
    assert [c["budget"] for c in curve] == [10, 20, 30]
    assert curve[0]["best_value"] <= curve[1]["best_value"] <= curve[2]["best_value"]
    s = summarize(recs)
    assert s["n"] == 30 and 0 < s["completion_rate"] <= 1
    # Regression: the report's budget rows are prefixes of the whole pool, not of its first n ideas.
    from csia.researcher.analysis.report import best_of_n_report

    rep = best_of_n_report(recs, env.spec.metric, {}, env_name="toy", title="t", budgets=[10, 20, 30], n=10)
    rows = {label: m.value for label, m, _ in rep.rows if m is not None}
    assert rows["best-of-30: mejor value (Fig. 4.7)"] == curve[2]["best_value"]
    assert rows["mejor rendimiento"] == curve[0]["best_value"]


# --------------------------------------------------------------------------- analysis and RL
def test_classifier_and_category_table() -> None:
    assert parse_category("Reasoning...\nCategory: **Hyper-parameter**") == "hyperparameter"
    assert parse_category("no verdict") is None
    env = load_env("toy")
    ideas = [
        "[Experiment] Larger lr.\n[Code Changes] In run.sh set --lr 0.2.",
        "[Experiment] Momentum.\n[Code Changes] In train.py add a momentum buffer.",
    ]
    cats = asyncio.run(classify_ideas(_client(), build_context(env), ideas))
    assert cats == ["hyperparameter", "algorithmic"]
    recs = [{"category": c, "value": 0.5, "metric": m} for c, m in zip(cats, [0.5, 0.7], strict=True)]
    t = category_table(recs, "max")
    assert t["hyperparameter"]["share"] == 0.5 and t["algorithmic"]["best_metric"] == 0.7


def test_grpo_advantages_and_mock_rl_improves(tmp_path: Path) -> None:
    adv = grpo_advantages([0.0, 1.0, 1.0, 0.0])
    assert sum(adv) == pytest.approx(0.0) and adv[1] > 0 > adv[0]
    good = "[Experiment] Good.\n[Code Changes] In run.sh set --lr 0.2 --epochs 60 --hidden 64."
    bad = "[Experiment] Bad.\n[Code Changes] In train.py import jax."
    policy = MockPolicy([good, bad, "no idea here"], lr=2.0)
    cfg = RLConfig(backend="mock", group_size=16, epochs=8)
    stats = asyncio.run(run_rl(policy, FakeEvaluator(), "context", cfg, tmp_path))
    assert len(stats) == 8 and stats[-1].mean_reward > stats[0].mean_reward
    assert policy.probs()[0] > 0.5  # the policy moves toward the rewarded idea
    assert all(s.max_reward >= s.mean_reward for s in stats)


def test_references_load() -> None:
    refs = load_references(REFS)
    assert refs["table4_1/grpo/search"].value == 69.4
    assert refs["baseline/nanogpt/val_loss"].value == 3.255
    assert len([k for k in refs if k.startswith("fig4_6/")]) == 60
