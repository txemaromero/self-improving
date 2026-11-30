"""Execution-guided evolutionary search — Algorithm 1 of the thesis (§4.5.1), literally::

     1: I_0 ← SampleIdeas(N)
     2: D_0 ← {(i, env.value(i)) : i ∈ I_0}
     3: for t = 1 to T do
     4:     a ← a(t)                                  ▷ (100 − a)% exploration rate
     5:     D_<t ← ⋃_{k=0}^{t−1} D_k
     6:     D⁺ ← {(i, r) ∈ D_<t : r > β}              ▷ positive trajectories
     7:     N_exp ← ⌊(a/100) N⌋,  N_expl ← N − N_exp
     8:     I_t^exp ← ExploitVariants(D⁺, N_exp)
     9:     D̃_<t ← SubsampleToContext(D_<t)
    10:     I_t^expl ← ExploreNovel(D̃_<t, N_expl)
    11:     I_t ← I_t^exp ∪ I_t^expl
    12:     D_t ← {(i, env.value(i)) : i ∈ I_t}
    13: end for
    14: return ⋃_{t=0}^{T} D_t

* ``value`` is maximised in every environment (accuracy; 1/loss for nanoGPT), so ``r > β`` is strict and one
  directional (DECISIONS D-RES-2, D-RES-3); failed executions (value None) are never positive;
* ``num_batches`` counts every batch including D_0: the thesis' "ten search epochs" are epochs 0–9, 500 ideas
  for GRPO and 800 for nanoGPT, i.e. T = 9 in this indexing (D-RES-4);
* with an empty D⁺ the whole epoch is exploration (D-RES-3, our choice);
* D_<t for SubsampleToContext holds every previous idea, failed ones included ("ideas from previous
  epochs", L3304).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.repro import derive_seed, stable_hash
from csia.researcher.ideator import Idea, Ideator, Scored, subsample_to_context
from csia.researcher.ideator.parse import parse_idea_text
from csia.researcher.search.evaluator import Evaluation, Evaluator
from csia.researcher.search.schedule import ScheduleConfig, exploitation_rate, split_batch
from csia.researcher.search.store import SearchStore


class SearchConfig(StrictModel):
    batch_size: int = Field(default=50, gt=0)  # N: 50 (GRPO), 80 (nanoGPT) (L3308–3309)
    num_batches: int = Field(default=10, gt=0)  # including D_0 (D-RES-4)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    beta: float | None = None  # baseline performance in value units; None: the environment's
    exploit_top_k: int | None = Field(default=None, gt=0)  # None: all of D⁺ (Algorithm 1)
    seed: int = 0


@dataclass
class EpochSummary:
    epoch: int
    a: float | None
    n_exploit: int
    n_explore: int
    n_positive_before: int
    completed: int
    max_value: float | None
    best_so_far: float | None


@dataclass
class SearchResult:
    records: list[dict[str, Any]]
    epochs: list[EpochSummary] = field(default_factory=list)
    interrupted: bool = False

    @property
    def best(self) -> dict[str, Any] | None:
        ok = [r for r in self.records if r.get("value") is not None]
        return max(ok, key=lambda r: r["value"]) if ok else None


def _record(t: int, k: int, kind: str, idea: Idea, ev: Evaluation) -> dict[str, Any]:
    return {
        "epoch": t,
        "index": k,
        "kind": kind,
        "idea": idea.text,
        "experiment": idea.experiment,
        "code_changes": idea.code_changes,
        "value": ev.value if ev.ok else None,
        "metric": ev.metric,
        "status": ev.status,
        "reason": ev.reason,
        **{f"x_{k2}": v for k2, v in ev.extra.items()},
    }


def _scored(records: Sequence[dict[str, Any]]) -> list[Scored]:
    out = []
    for r in records:
        idea = parse_idea_text(r["idea"]) or Idea(r.get("experiment", r["idea"]), r.get("code_changes", ""))
        out.append(Scored(idea, r.get("value")))
    return out


def config_hash(cfg: SearchConfig, *, env_name: str, beta: float, extra: dict[str, Any] | None = None) -> str:
    return stable_hash(
        {"search": cfg.model_dump(mode="json"), "env": env_name, "beta": beta, **(extra or {})}
    )


async def _plan_epoch(
    t: int,
    ideator: Ideator,
    context: str,
    cfg: SearchConfig,
    previous: Sequence[dict[str, Any]],
    *,
    beta: float,
) -> list[dict[str, Any]]:
    """The ideas of epoch ``t`` (lines 1 and 4–11 of Algorithm 1), with their kind and the plan."""
    exclude = {(parse_idea_text(r["idea"]) or Idea(r["idea"], "")).key() for r in previous}
    if t == 0:
        ideas = await ideator.sample_ideas(context, cfg.batch_size, salt="epoch-0", exclude=exclude)
        return [{"kind": "initial", "idea": i.text} for i in ideas]
    a = exploitation_rate(cfg.schedule, t, cfg.num_batches - 1)
    positives = sorted(
        (r for r in previous if r.get("value") is not None and r["value"] > beta), key=lambda r: -r["value"]
    )
    n_pos = len(positives)
    if cfg.exploit_top_k is not None:
        positives = positives[: cfg.exploit_top_k]
    n_exp, n_expl = split_batch(a, cfg.batch_size, have_positives=bool(positives))
    exploit = await ideator.exploit_variants(
        context, _scored(positives), n_exp, baseline=beta, salt=f"epoch-{t}", exclude=exclude
    )
    exclude |= {i.key() for i in exploit}
    rng = random.Random(derive_seed(cfg.seed, "subsample", t))
    shown = subsample_to_context(
        _scored(previous),
        ideator.cfg.context_budget_tokens,
        rng=rng,
        show_scores=ideator.cfg.show_scores_explore,
    )
    explore = await ideator.explore_novel(
        context, shown, cfg.batch_size - len(exploit), salt=f"epoch-{t}", exclude=exclude
    )
    plan = {"a": a, "n_exp_planned": n_exp, "n_expl_planned": n_expl, "n_positive": n_pos}
    return [{"kind": "exploit", "idea": i.text, **plan} for i in exploit] + [
        {"kind": "explore", "idea": i.text, **plan} for i in explore
    ]


async def evolutionary_search(
    ideator: Ideator,
    evaluator: Evaluator,
    context: str,
    cfg: SearchConfig,
    store: SearchStore,
    *,
    beta: float,
    stop_after_epoch: int | None = None,
) -> SearchResult:
    """Run (or resume) Algorithm 1; ``stop_after_epoch`` simulates an interruption after that epoch."""
    result = SearchResult(records=[])
    best: float | None = None
    for t in range(cfg.num_batches):
        if store.has_results(t):
            recs = store.load_results(t)
            result.records.extend(recs)
            best = _best(best, recs)
            result.epochs.append(_summary(t, None, recs, 0, best, cfg))
            continue
        if stop_after_epoch is not None and t > stop_after_epoch:  # never compute past the stop epoch
            result.interrupted = True
            break
        loaded = store.load_ideas(t)
        if loaded is None:
            planned = await _plan_epoch(t, ideator, context, cfg, result.records, beta=beta)
            store.save_ideas(t, planned)
        else:
            planned = loaded
        ideas_t = [parse_idea_text(p["idea"]) or Idea(p["idea"], "") for p in planned]
        evals = await evaluator.evaluate([i.text for i in ideas_t]) if ideas_t else []
        recs = [
            _record(t, k, p["kind"], i, ev)
            for k, (p, i, ev) in enumerate(zip(planned, ideas_t, evals, strict=True))
        ]
        for r, p in zip(recs, planned, strict=True):
            r.update({k: v for k, v in p.items() if k not in ("kind", "idea")})
        store.save_results(t, recs)
        result.records.extend(recs)
        best = _best(best, recs)
        a_used = float(planned[0]["a"]) if planned and planned[0].get("a") is not None else None
        n_pos_used = int(planned[0].get("n_positive", 0) or 0) if planned else 0
        result.epochs.append(_summary(t, a_used, recs, n_pos_used, best, cfg))
        store.update_meta(completed_epochs=t + 1, best_value=best)
    return result


def _best(best: float | None, recs: Sequence[dict[str, Any]]) -> float | None:
    vals = [float(r["value"]) for r in recs if r.get("value") is not None]
    if not vals:
        return best
    return max(vals) if best is None else max(best, *vals)


def _summary(
    t: int, a: float | None, recs: Sequence[dict[str, Any]], n_pos: int, best: float | None, cfg: SearchConfig
) -> EpochSummary:
    vals = [r["value"] for r in recs if r.get("value") is not None]
    if a is None and recs:
        a = recs[0].get("a")
        n_pos = recs[0].get("n_positive", n_pos) or 0
    return EpochSummary(
        epoch=t,
        a=a,
        n_exploit=sum(r["kind"] == "exploit" for r in recs),
        n_explore=sum(r["kind"] == "explore" for r in recs),
        n_positive_before=n_pos,
        completed=len(vals),
        max_value=max(vals) if vals else None,
        best_so_far=best,
    )
