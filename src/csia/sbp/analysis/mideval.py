"""Mideval: a quality gate before each large synthesis run (App. B.2.3).

"Before each large-scale synthesis run—on the order of billions of tokens—we first synthesize a small
subset of data to evaluate its quality. We call this step 'mideval.' We use LM-as-a-judge to evaluate three
quality metrics: Pair-relevance (whether the seed and synthesized documents share the same topic, entity,
or event), Pair-novelty (whether the synthesized content differs substantively from near-duplicates), and
Non-repetition (absence of repeated sentence patterns in the output)." (B.2.3, memoria.txt L5412-5418)

What the thesis leaves open, and what is done here (DECISIONS D-SBP-3, D-SBP-5):

* the prompts are "in the code repository", which is not public: the three prompts are designed
  (``mideval_relevance_v1``, ``mideval_novelty_v1``, ``repetition_v1``; see
  :mod:`csia.sbp.analysis.prompts`);
* Pair-novelty is ``1 -`` the near-duplicate rate under the novelty prompt (D-SBP-5); Non-repetition is
  ``1 -`` the repetition rate of the synthesized documents;
* the sample size, thresholds and the blocking rule are not given. Defaults (D-SBP-3, [REVISAR]):
  200 pairs (8 in ``smoke`` configs), Pair-relevance >= 0.5, Pair-novelty >= 0.5,
  Non-repetition >= 0.9; the gate passes iff every metric reaches its threshold, and it also fails
  when fewer than ``min_judged_fraction`` of the items got a parseable verdict;
* D-SBP-3 asks for thresholds "calibrated against the real pairs in the run itself": when
  ``calibrate_on_real_pairs`` is set and real neighbour pairs (d1, d2) from D_ST are given, the same three
  metrics are measured on them and each threshold becomes ``min(threshold, real_value - margin)``, so the
  gate never demands more than the real pairs achieve. The real-pair metrics are reported either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.llm import CostEstimate, LLMClient, PriceTable
from csia.sbp.analysis.judges import (
    JudgeOutcome,
    JudgeSettings,
    Rate,
    estimate_judge_cost,
    label_rate,
    parse_verdict,
    run_judge,
    run_sync,
    sample_indices,
)

Pair = tuple[str, str]
METRICS = ("pair_relevance", "pair_novelty", "non_repetition")


class MidevalConfig(StrictModel):
    """Mideval gate (App. B.2.3). Thresholds and sample size are DECISIONS D-SBP-3 defaults."""

    sample_size: int = Field(default=200, gt=0)  # D-SBP-3: 200 (paper), 8 (smoke)
    min_pair_relevance: float = Field(default=0.5, ge=0.0, le=1.0)  # D-SBP-3 [REVISAR]
    min_pair_novelty: float = Field(default=0.5, ge=0.0, le=1.0)  # D-SBP-3 [REVISAR]
    min_non_repetition: float = Field(default=0.9, ge=0.0, le=1.0)  # D-SBP-3 [REVISAR]
    min_judged_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    calibrate_on_real_pairs: bool = False
    calibration_margin: float = Field(default=0.1, ge=0.0, le=1.0)
    relevance_prompt: str = "mideval_relevance_v1.txt"
    novelty_prompt: str = "mideval_novelty_v1.txt"
    repetition_prompt: str = "repetition_v1.txt"
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    seed: int = 0

    def thresholds(self) -> dict[str, float]:
        return {
            "pair_relevance": self.min_pair_relevance,
            "pair_novelty": self.min_pair_novelty,
            "non_repetition": self.min_non_repetition,
        }


class MidevalFailed(RuntimeError):
    """Raised by :meth:`MidevalResult.raise_if_failed`: the full synthesis must not start."""


@dataclass
class MidevalResult:
    passed: bool
    reasons: list[str]
    metrics: dict[str, Rate]
    thresholds: dict[str, float]  # effective thresholds (after calibration, if any)
    reference: dict[str, Rate] | None  # the same metrics on real pairs, when given
    n_pairs: int
    sample_indices: list[int]
    verdicts: list[dict[str, Any]] = field(default_factory=list)

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise MidevalFailed("mideval gate failed: " + "; ".join(self.reasons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "thresholds": self.thresholds,
            "reference_real_pairs": None
            if self.reference is None
            else {k: v.to_dict() for k, v in self.reference.items()},
            "n_pairs": self.n_pairs,
            "sample_indices": self.sample_indices,
        }

    def summary(self) -> str:
        lines = [f"mideval {'PASSED' if self.passed else 'FAILED'} on {self.n_pairs} synthesized pairs"]
        for name in METRICS:
            ref = "" if self.reference is None else f" (real pairs: {self.reference[name].rate})"
            lines.append(f"  {self.metrics[name]} >= {self.thresholds[name]:.3f}?{ref}")
        lines += [f"  reason: {r}" for r in self.reasons]
        return "\n".join(lines)


def gate(
    metrics: dict[str, Rate], thresholds: dict[str, float], *, min_judged_fraction: float, n_items: int
) -> tuple[bool, list[str]]:
    """Pass iff every metric is measured on enough items and reaches its threshold; returns the reasons
    for failing (empty when passing)."""
    reasons: list[str] = []
    for name in METRICS:
        r = metrics[name]
        if n_items == 0 or r.rate is None:
            reasons.append(f"{name}: no parseable judge verdict")
            continue
        if r.n < min_judged_fraction * n_items:
            reasons.append(f"{name}: only {r.n}/{n_items} items judged (< {min_judged_fraction:.0%})")
        if r.rate < thresholds[name]:
            reasons.append(f"{name} = {r.rate:.3f} < threshold {thresholds[name]:.3f}")
    return not reasons, reasons


def calibrated_thresholds(cfg: MidevalConfig, reference: dict[str, Rate] | None) -> dict[str, float]:
    """``min(threshold, real_value - margin)`` per metric when calibration is on (DECISIONS D-SBP-3)."""
    out = cfg.thresholds()
    if not cfg.calibrate_on_real_pairs or reference is None:
        return out
    for name, thr in out.items():
        ref = reference[name].rate
        if ref is not None:
            out[name] = max(0.0, min(thr, ref - cfg.calibration_margin))
    return out


def _sample(pairs: Sequence[Pair], cfg: MidevalConfig, salt: int) -> tuple[list[int], list[Pair]]:
    idx = sample_indices(len(pairs), cfg.sample_size, cfg.seed + salt)
    return idx, [pairs[i] for i in idx]


async def measure_pairs(
    client: LLMClient, pairs: Sequence[Pair], cfg: MidevalConfig, *, tag: str = "sbp/mideval"
) -> tuple[dict[str, Rate], list[dict[str, Any]]]:
    """Pair-relevance, Pair-novelty and Non-repetition of ``pairs`` (all of them, no sampling)."""
    pair_items = [{"doc1": d1, "doc2": d2} for d1, d2 in pairs]
    doc_items = [{"document": d2} for _, d2 in pairs]
    s = cfg.judge
    relevance: list[JudgeOutcome[str]] = await run_judge(
        client,
        cfg.relevance_prompt,
        pair_items,
        lambda t: parse_verdict(t, ("RELEVANT", "IRRELEVANT")),
        s,
        tag=f"{tag}/relevance",
    )
    novelty: list[JudgeOutcome[str]] = await run_judge(
        client,
        cfg.novelty_prompt,
        pair_items,
        lambda t: parse_verdict(t, ("NOVEL", "NEAR-DUPLICATE", "NOT NEAR-DUPLICATE")),
        s,
        tag=f"{tag}/novelty",
    )
    repetition: list[JudgeOutcome[str]] = await run_judge(
        client,
        cfg.repetition_prompt,
        doc_items,
        lambda t: parse_verdict(t, ("REPETITIVE", "NOT REPETITIVE")),
        s,
        tag=f"{tag}/repetition",
    )
    metrics = {
        "pair_relevance": label_rate("pair_relevance", relevance, "RELEVANT", s),
        # D-SBP-5: Pair-novelty = 1 - near-duplicate rate. "NOT NEAR-DUPLICATE" is accepted so that
        # ``novelty_prompt: pair_copying_v1.txt`` gives exactly 1 - Pair-copying.
        "pair_novelty": label_rate("pair_near_duplicate", novelty, "NEAR-DUPLICATE", s).complement(
            "pair_novelty"
        ),
        "non_repetition": label_rate("repetition", repetition, "REPETITIVE", s).complement("non_repetition"),
    }
    verdicts = [
        {
            "relevance": r.value,
            "novelty": n.value,
            "repetition": p.value,
            "attempts": [r.attempts, n.attempts, p.attempts],
        }
        for r, n, p in zip(relevance, novelty, repetition, strict=True)
    ]
    return metrics, verdicts


async def run_mideval(
    client: LLMClient,
    pairs: Sequence[Pair],
    cfg: MidevalConfig,
    *,
    real_pairs: Sequence[Pair] | None = None,
) -> MidevalResult:
    """Judge a sample of synthesized ``pairs`` (d1, d2) and apply the gate (App. B.2.3)."""
    idx, sample = _sample(pairs, cfg, 0)
    metrics, verdicts = await measure_pairs(client, sample, cfg)
    reference = None
    if real_pairs is not None and len(real_pairs) > 0:
        _, real_sample = _sample(real_pairs, cfg, 1)
        reference, _ = await measure_pairs(client, real_sample, cfg, tag="sbp/mideval-real")
    thresholds = calibrated_thresholds(cfg, reference)
    passed, reasons = gate(
        metrics, thresholds, min_judged_fraction=cfg.min_judged_fraction, n_items=len(sample)
    )
    return MidevalResult(passed, reasons, metrics, thresholds, reference, len(sample), idx, verdicts)


def run_mideval_sync(
    client: LLMClient,
    pairs: Sequence[Pair],
    cfg: MidevalConfig,
    *,
    real_pairs: Sequence[Pair] | None = None,
) -> MidevalResult:
    return run_sync(run_mideval(client, pairs, cfg, real_pairs=real_pairs))


def estimate_mideval_cost(
    pairs: Sequence[Pair],
    cfg: MidevalConfig,
    *,
    model: str,
    prices: PriceTable | None = None,
    real_pairs: Sequence[Pair] | None = None,
    expected_output_tokens: int | None = None,
) -> CostEstimate:
    """Three judge requests per sampled pair (plus the real pairs when given); re-samples not included."""
    total = CostEstimate(usd=0.0)
    sets = [_sample(pairs, cfg, 0)[1]]
    if real_pairs:
        sets.append(_sample(real_pairs, cfg, 1)[1])
    for sample in sets:
        pair_items = [{"doc1": d1, "doc2": d2} for d1, d2 in sample]
        doc_items = [{"document": d2} for _, d2 in sample]
        for prompt, items in (
            (cfg.relevance_prompt, pair_items),
            (cfg.novelty_prompt, pair_items),
            (cfg.repetition_prompt, doc_items),
        ):
            total = total + estimate_judge_cost(
                prompt,
                items,
                cfg.judge,
                model=model,
                prices=prices,
                expected_output_tokens=expected_output_tokens,
            )
    return total
