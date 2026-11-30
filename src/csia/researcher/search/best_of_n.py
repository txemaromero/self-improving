"""Best-of-N search (§4.3) and the budget-matched comparison with Algorithm 1 (§4.5.3, Fig. 4.7).

§4.3 samples N = 50 ideas per model and reports "(1) completion rate—the percentage of ideas successfully
executed with a valid (non-zero) result; (2) average performance—the average validation accuracy or loss
across all successfully executed ideas; (3) best performance" (L3072–3076). §4.5.3 compares "the first 3
epochs of execution-guided search using GPT-5 with best-of-N results for GPT-5 with N ∈ {80, 160, 240}"
(L3375–3381).

For the comparison, one pool of max(N) ideas is sampled and the smaller budgets are its prefixes: ideas are
requested in fixed-size calls with deterministic sample indices, so a prefix is exactly what a run with the
smaller N would have sampled (our choice; it saves executions).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from csia.researcher.ideator import Ideator
from csia.researcher.search.evaluator import Evaluator
from csia.researcher.search.evolutionary import _record
from csia.researcher.search.metrics import summarize
from csia.researcher.search.store import SearchStore


async def best_of_n(
    ideator: Ideator, evaluator: Evaluator, context: str, n: int, store: SearchStore
) -> list[dict[str, Any]]:
    """Sample and execute ``n`` ideas (resumable through ``store`` like a one-epoch search)."""
    if store.has_results(0):
        return store.load_results(0)
    planned = store.load_ideas(0)
    if planned is None:
        ideas = await ideator.sample_ideas(context, n, salt="best-of-n")
        planned = [{"kind": "initial", "idea": i.text} for i in ideas]
        store.save_ideas(0, planned)
    from csia.researcher.ideator.parse import Idea, parse_idea_text

    parsed = [parse_idea_text(p["idea"]) or Idea(p["idea"], "") for p in planned]
    evals = await evaluator.evaluate([i.text for i in parsed])
    recs = [_record(0, k, "initial", i, ev) for k, (i, ev) in enumerate(zip(parsed, evals, strict=True))]
    store.save_results(0, recs)
    return recs


def budget_curve(records: Sequence[dict[str, Any]], budgets: Sequence[int]) -> list[dict[str, Any]]:
    """Best-of-N metrics on the first ``n`` ideas for every budget ``n`` (Fig. 4.7)."""
    out = []
    for n in sorted(budgets):
        s = summarize(records[:n])
        out.append({"budget": n, **s})
    return out
