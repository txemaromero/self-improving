"""Appendix analyses run after the main pipeline by ``csia sbp pair-analysis`` (App. B.1.1, B.1.3).

* **Fig. B.2(b, c)** (App. B.1.1, memoria.txt L4905-4908; caption L4964-4967): "the fraction of duplicate
  pairs when we subsample 1K pairs around a specific similarity score" and "the fraction of relevant
  documents", "using the metric defined in §3.5.2". The pairing stage already samples up to
  ``pairing.analysis.samples_per_bin`` candidate pairs per similarity bin (``analysis/bin_samples.jsonl``,
  with texts); :func:`run_pair_bins` judges each of them with the Table 3.3 Pair-copying and
  Pair-irrelevance prompts and settings (``analysis.quality``) and writes the per-bin rates. The published
  panels plot Pair-copying and Pair-irrelevance (their y labels), as fractions.
* **Table B.1** (App. B.1.3, L5016-5019 and L5063-5071; table L5191-5199): "we train the synthesizer on
  random document pairs as an ablation" and compare the embedding similarity between d1 and the target.
  :func:`random_index_pairs` builds the random training pairs (same d1s as D_ST, d2 drawn uniformly among
  the other documents; the thesis does not say how they were drawn) and :func:`similarity_sets` the four
  pair sets of the table. The synthesizer training itself is pipeline glue (:mod:`csia.sbp.pipeline`).

External LMs act only as judges (no distillation, §3.2); the judge cost is estimated and confirmed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from csia.core.data import read_jsonl, write_jsonl
from csia.core.llm import CostEstimate, LLMClient, PriceTable, confirm_cost
from csia.sbp.analysis.judges import JudgeOutcome, estimate_judge_cost, parse_verdict, run_judge, run_sync
from csia.sbp.analysis.quality_metrics import QualityConfig
from csia.sbp.pairing.analysis import rates_by_bin

if TYPE_CHECKING:
    from csia.sbp.config import SBPRunConfig

Pair = tuple[str, str]
PAIR_BINS_JSON = "pair_bins.json"
SIMILARITY_JSON = "similarity.json"
COPYING_LABELS = ("NEAR-DUPLICATE", "NOT NEAR-DUPLICATE")  # pair_copying_v1 (Table 3.3)
RELEVANCE_LABELS = ("RELEVANT", "IRRELEVANT")  # pair_irrelevance_v1 (Table 3.3)


# --------------------------------------------------------------------------- Fig. B.2(b, c)
def _items(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    missing = [i for i, r in enumerate(records) if "text1" not in r or "text2" not in r]
    if missing:
        raise ValueError(
            "the bin samples have no texts (set pairing.analysis.include_text=true and re-run the pairing)"
        )
    return [{"doc1": str(r["text1"]), "doc2": str(r["text2"])} for r in records]


def estimate_pair_bins_cost(
    records: Sequence[dict[str, Any]], quality: QualityConfig, *, model: str, prices: PriceTable | None = None
) -> CostEstimate:
    """Two judge requests per sampled pair (Pair-copying and Pair-irrelevance); re-samples excluded."""
    items = _items(records)
    return estimate_judge_cost(
        quality.pair_copying_prompt, items, quality.judge, model=model, prices=prices
    ) + estimate_judge_cost(quality.pair_irrelevance_prompt, items, quality.judge, model=model, prices=prices)


def judge_bin_samples(
    client: LLMClient, records: Sequence[dict[str, Any]], quality: QualityConfig
) -> list[dict[str, Any]]:
    """The records (without texts) with ``pair_copying`` / ``pair_irrelevance`` booleans (``None`` when the
    judge answer never parsed)."""
    items = _items(records)

    async def both() -> tuple[list[JudgeOutcome[str]], list[JudgeOutcome[str]]]:
        copying = await run_judge(
            client,
            quality.pair_copying_prompt,
            items,
            lambda t: parse_verdict(t, COPYING_LABELS),
            quality.judge,
            tag="sbp/pair_bins/pair_copying",
        )
        relevance = await run_judge(
            client,
            quality.pair_irrelevance_prompt,
            items,
            lambda t: parse_verdict(t, RELEVANCE_LABELS),
            quality.judge,
            tag="sbp/pair_bins/pair_irrelevance",
        )
        return copying, relevance

    copying, relevance = run_sync(both())
    out = []
    for rec, c, r in zip(records, copying, relevance, strict=True):
        row = {k: v for k, v in rec.items() if k not in ("text1", "text2")}
        row["pair_copying"] = None if c.value is None else c.value == "NEAR-DUPLICATE"
        row["pair_irrelevance"] = None if r.value is None else r.value == "IRRELEVANT"
        out.append(row)
    return out


def run_pair_bins(
    cfg: SBPRunConfig, *, samples_path: str | Path, out_dir: Path, yes: bool = False
) -> dict[str, Any]:
    """Judge the pairing stage's per-bin samples and write ``pair_bins.json`` (Fig. B.2(b, c))."""
    from csia.sbp.analysis.config import judge_client

    records = list(read_jsonl(samples_path))
    quality = cfg.analysis.quality
    client = judge_client(cfg)
    confirm_cost(
        estimate_pair_bins_cost(records, quality, model=cfg.judge.model, prices=client.prices),
        cfg.cost.confirm_threshold_usd,
        yes,
    )
    judged = judge_bin_samples(client, records, quality) if records else []
    write_jsonl(out_dir / "judged.jsonl", judged)
    result = {
        "n_samples": len(judged),
        "pair_copying_by_bin": rates_by_bin(judged, "pair_copying"),
        "pair_irrelevance_by_bin": rates_by_bin(judged, "pair_irrelevance"),
        "judge": f"{cfg.judge.backend}/{cfg.judge.model}",
        "judge_usage": client.summary(),
    }
    (out_dir / PAIR_BINS_JSON).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- Table B.1
def random_index_pairs(pairs: npt.NDArray[np.int64], n_docs: int, *, seed: int) -> npt.NDArray[np.int64]:
    """Random-pair training set for the ablation (App. B.1.3): the d1 of every D_ST pair, with a d2 drawn
    uniformly among the other ``n_docs - 1`` documents (seeded)."""
    if n_docs < 2:
        raise ValueError("need at least two documents to draw random pairs")
    d1 = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)[:, 0]
    rng = np.random.default_rng(seed)
    offset = rng.integers(1, n_docs, size=d1.shape[0])  # never d1 itself
    return np.stack([d1, (d1 + offset) % n_docs], axis=1).astype(np.int64)


def sample_rows(n_total: int, k: int | None, seed: int) -> list[int]:
    """Up to ``k`` distinct indices of ``range(n_total)``, uniformly (sorted); all when ``k`` is None."""
    if k is None or k >= n_total:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=k, replace=False))


def similarity_sets(
    d_texts: Sequence[str],
    pairs: npt.NDArray[np.int64],
    synthetic: Sequence[dict[str, Any]],
    random_synthetic: Sequence[dict[str, Any]],
    *,
    samples: int | None,
    seed: int,
) -> dict[str, list[Pair]]:
    """The four pair sets of Table B.1, each with up to ``samples`` pairs: nearest-neighbour pairs, random
    pairs with the same d1s, (d1, SBP generation) and (d1, random-pair-synthesizer generation)."""
    from csia.sbp.analysis.random_pairs import random_pairs_like

    idx = sample_rows(len(pairs), samples, seed)
    paired = [(d_texts[int(pairs[i, 0])], d_texts[int(pairs[i, 1])]) for i in idx]
    syn_idx = sample_rows(len(synthetic), samples, seed + 1)
    rnd_idx = sample_rows(len(random_synthetic), samples, seed + 2)
    return {
        "paired": paired,
        "random": random_pairs_like(paired, d_texts, seed=seed + 3),
        "generated_sbp": [(d_texts[int(synthetic[i]["d1"])], str(synthetic[i]["text"])) for i in syn_idx],
        "generated_random": [
            (d_texts[int(random_synthetic[i]["d1"])], str(random_synthetic[i]["text"])) for i in rnd_idx
        ],
    }
