"""Hyperparameter vs algorithmic ideas (§4.6, Table 4.2).

"We classify all generated ideas into either hyper-parameter tuning (ideas implementable by changing existing
configs) or algorithmic (ideas requiring changes not supported by the baseline codebase) using an LLM judge"
(L3412–3415). The judge model and the prompt are not in the thesis (DECISIONS D-RES-1, D-RES-13): the prompt
``classify_v1`` is ours and the judge is configuration. Unparseable answers are re-sampled (new
``sample_index``) up to ``max_attempts`` times and otherwise left unclassified.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from importlib import resources
from statistics import mean
from typing import Any

from csia.core.llm import CostEstimate, LLMClient, LLMRequest

TAG = "researcher/classify"
CATEGORIES = ("hyperparameter", "algorithmic")
_VERDICT = re.compile(r"Category:\s*\**\s*(hyper[- ]?parameter|algorithmic)", re.IGNORECASE)


def load_classify_prompt() -> str:
    return (
        resources.files("csia.researcher.analysis.prompts")
        .joinpath("classify_v1.txt")
        .read_text(encoding="utf-8")
    )


def parse_category(text: str) -> str | None:
    found = _VERDICT.findall(text)
    if not found:
        return None
    v = found[-1].lower().replace("-", "").replace(" ", "")
    return "hyperparameter" if v.startswith("hyper") else "algorithmic"


def _request(prompt: str, context: str, idea: str, k: int, attempt: int) -> LLMRequest:
    return LLMRequest.from_prompt(
        prompt.format(context=context, idea=idea), max_tokens=512, sample_index=1000 * attempt + k, tag=TAG
    )


async def classify_ideas(
    client: LLMClient, context: str, ideas: Sequence[str], *, max_attempts: int = 3
) -> list[str | None]:
    prompt = load_classify_prompt()
    out: list[str | None] = [None] * len(ideas)
    pending = list(range(len(ideas)))
    for attempt in range(max_attempts):
        if not pending:
            break
        comps = await client.batch([_request(prompt, context, ideas[k], k, attempt) for k in pending])
        nxt = []
        for k, c in zip(pending, comps, strict=True):
            cat = parse_category(c.text) if c is not None else None
            if cat is None:
                nxt.append(k)
            else:
                out[k] = cat
        pending = nxt
    return out


def estimate_classify_cost(client: LLMClient, context: str, ideas: Sequence[str]) -> CostEstimate:
    prompt = load_classify_prompt()
    return client.estimate(
        [_request(prompt, context, i, k, 0) for k, i in enumerate(ideas)], expected_output_tokens=128
    )


def category_table(records: Sequence[dict[str, Any]], direction: str) -> dict[str, dict[str, Any]]:
    """Table 4.2: share, mean and best metric per category (over executed ideas for mean and best)."""
    n = len(records)
    table = {}
    for cat in CATEGORIES:
        recs = [r for r in records if r.get("category") == cat]
        metrics = [
            float(r["metric"]) for r in recs if r.get("value") is not None and r.get("metric") is not None
        ]
        best = (max(metrics) if direction == "max" else min(metrics)) if metrics else None
        table[cat] = {
            "share": len(recs) / n if n else None,
            "n": len(recs),
            "mean_metric": mean(metrics) if metrics else None,
            "best_metric": best,
        }
    table["unclassified"] = {"n": sum(r.get("category") is None for r in records)}
    return table
