"""Quality indicators of synthesized text (Table 3.3, §3.5.2; App. B.2.2).

Five indicators, all lower-is-better, measured on the synthesized documents and, "to establish a reference",
on real documents (§3.5.2, memoria.txt L2481-2484):

* **Repetition**: "A document may contain too many repeated sentences or patterns. Repetition rate refers
  to the fraction of documents that exhibit this problematic behavior" (L2487-2489). LM judge
  (``repetition_v1``, designed: the thesis' prompt is not printed, DECISIONS D-SBP-3) on 1,000 sampled
  documents (L2507-2509).
* **Duplicate@1M**: "the fraction of unique documents (determined by Jaccard similarity at a threshold of
  0.6) when 1M documents are sampled" (L2490-2493), measured by "rule-based filtering" (L2511-2562).
  Implemented per DECISIONS D-SBP-6 as the fraction of documents with at least one *other* document at
  estimated Jaccard >= 0.6 (MinHash-LSH over normalised word 5-shingles, :mod:`csia.core.text`; MinHash
  is our choice). Also reported: its complement (``unique_fraction``) and the share of documents a
  deduplication would remove keeping one per near-duplicate cluster (``dedup_removed_fraction``,
  ``1 - n_clusters / n``), the other reading of "fraction of unique documents".
* **Non-factual**: the B.2.2 prompt, printed in the thesis and used verbatim (``factuality_thesis``),
  on 10,000 sampled documents (L2509-2511, L5323-5326). Each document falls in one of three bins (Table
  B.5): factuality undefined, no factual error, factual error. The Non-factual rate is the share of
  "factual error" among *all* judged documents, undefined ones included: Table B.5's 1.81% / 15.09% /
  8.65% are Table 3.3's 1.8% / 15.1% / 8.7%.
* **Pair-irrelevance**: "The synthesized d2 is considered relevant to d1 if they pertain to the same
  topic, event, entity, person, place, or object. Pair-irrelevance refers to the fraction of synthesized d2
  that is not relevant to d1" (L2499-2501). LM judge (``pair_irrelevance_v1``) on 1,000 pairs.
* **Pair-copying**: "d1 and d2 are considered near-duplicates if they are almost identical, except for
  some extra white spaces, line breaks, or punctuation" (L2503-2505). LM judge (``pair_copying_v1``) on
  1,000 pairs. Both pair metrics are "n.a." for real data in Table 3.3; they are computed for real pairs
  only if pairs are given.

Rates exclude items whose judge answer never parsed (counted in ``n_unparsed``) and carry bootstrap CIs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from datasketch import MinHashLSH
from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.eval import Measured, ReferenceValue, Report
from csia.core.llm import CostEstimate, LLMClient, PriceTable
from csia.core.repro import derive_seed
from csia.core.text import minhash_signature
from csia.sbp.analysis.judges import (
    JudgeSettings,
    Rate,
    estimate_judge_cost,
    parse_factuality,
    parse_verdict,
    rate_of,
    run_judge,
    run_sync,
    sample_indices,
)

Pair = tuple[str, str]
Metric = Literal["repetition", "duplicate_1m", "non_factual", "pair_irrelevance", "pair_copying"]
QUALITY_METRICS: tuple[Metric, ...] = (
    "repetition",
    "duplicate_1m",
    "non_factual",
    "pair_irrelevance",
    "pair_copying",
)
LABELS = {
    "repetition": "Repetition",
    "duplicate_1m": "Duplicate@1M",
    "non_factual": "Non-factual",
    "pair_irrelevance": "Pair-irrelevance",
    "pair_copying": "Pair-copying",
}


class QualityConfig(StrictModel):
    """Table 3.3 indicators. Sample sizes are the thesis' (§3.5.2); ``None`` means "use everything"."""

    metrics: list[Metric] = Field(default_factory=lambda: list(QUALITY_METRICS))
    repetition_samples: int | None = Field(default=1000, gt=0)  # §3.5.2 L2507-2509
    pair_samples: int | None = Field(default=1000, gt=0)  # §3.5.2 L2507-2509
    non_factual_samples: int | None = Field(default=10_000, gt=0)  # §3.5.2 L2509-2511, B.2.2 L5323
    duplicate_max_docs: int | None = Field(default=1_000_000, gt=0)  # "Duplicate@1M", L2490-2493
    duplicate_threshold: float = Field(default=0.6, gt=0.0, le=1.0)  # Jaccard 0.6, L2491
    minhash_num_perm: int = Field(default=128, gt=0)  # DECISIONS D-SBP-6 (MinHash is our choice)
    minhash_shingle_size: int = Field(default=5, gt=0)
    minhash_seed: int = 1
    repetition_prompt: str = "repetition_v1.txt"
    factuality_prompt: str = "factuality_thesis.txt"  # App. B.2.2, literal
    pair_irrelevance_prompt: str = "pair_irrelevance_v1.txt"
    pair_copying_prompt: str = "pair_copying_v1.txt"
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    seed: int = 0


# --------------------------------------------------------------------------- Duplicate@1M
@dataclass(frozen=True)
class DuplicateStats:
    n_docs: int
    n_with_duplicate: int
    duplicate_fraction: float  # Duplicate@1M (DECISIONS D-SBP-6)
    unique_fraction: float  # 1 - duplicate_fraction
    n_clusters: int
    dedup_removed_fraction: float  # 1 - n_clusters / n_docs
    threshold: float
    num_perm: int
    shingle_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def duplicate_stats(
    texts: Sequence[str],
    *,
    threshold: float = 0.6,
    num_perm: int = 128,
    shingle_size: int = 5,
    seed: int = 1,
) -> DuplicateStats:
    """Near-duplicate statistics of ``texts`` (MinHash-LSH; candidates verified with the MinHash Jaccard
    estimate, as :func:`csia.core.text.near_duplicate_flags`), plus near-duplicate clusters (union-find
    over the verified pairs)."""
    n = len(texts)
    if n == 0:
        return DuplicateStats(0, 0, 0.0, 1.0, 0, 0.0, threshold, num_perm, shingle_size)
    sigs = [minhash_signature(t, num_perm=num_perm, shingle_size=shingle_size, seed=seed) for t in texts]
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, s in enumerate(sigs):
        lsh.insert(str(i), s)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    flags = [False] * n
    for i, s in enumerate(sigs):
        for key in lsh.query(s):
            j = int(key)
            if j != i and s.jaccard(sigs[j]) >= threshold:
                flags[i] = True
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    n_dup = sum(flags)
    n_clusters = len({find(i) for i in range(n)})
    return DuplicateStats(
        n_docs=n,
        n_with_duplicate=n_dup,
        duplicate_fraction=n_dup / n,
        unique_fraction=1.0 - n_dup / n,
        n_clusters=n_clusters,
        dedup_removed_fraction=1.0 - n_clusters / n,
        threshold=threshold,
        num_perm=num_perm,
        shingle_size=shingle_size,
    )


def duplicate_at_1m(texts: Sequence[str], cfg: QualityConfig, *, source: str = "") -> DuplicateStats:
    """Duplicate@1M on up to ``cfg.duplicate_max_docs`` documents sampled uniformly from ``texts``."""
    idx = sample_indices(len(texts), cfg.duplicate_max_docs, derive_seed(cfg.seed, source, "duplicate"))
    return duplicate_stats(
        [texts[i] for i in idx],
        threshold=cfg.duplicate_threshold,
        num_perm=cfg.minhash_num_perm,
        shingle_size=cfg.minhash_shingle_size,
        seed=cfg.minhash_seed,
    )


# --------------------------------------------------------------------------- results
@dataclass
class QualityRow:
    source: str
    repetition: Rate | None = None
    duplicate: DuplicateStats | None = None
    non_factual: Rate | None = None
    factuality: dict[str, float] | None = None  # Table B.5 bins (fractions of judged documents)
    pair_irrelevance: Rate | None = None
    pair_copying: Rate | None = None

    def rate(self, metric: Metric) -> float | None:
        if metric == "duplicate_1m":
            return None if self.duplicate is None else self.duplicate.duplicate_fraction
        r: Rate | None = getattr(self, metric)
        return None if r is None else r.rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "repetition": None if self.repetition is None else self.repetition.to_dict(),
            "duplicate_1m": None if self.duplicate is None else self.duplicate.to_dict(),
            "non_factual": None if self.non_factual is None else self.non_factual.to_dict(),
            "factuality_bins": self.factuality,
            "pair_irrelevance": None if self.pair_irrelevance is None else self.pair_irrelevance.to_dict(),
            "pair_copying": None if self.pair_copying is None else self.pair_copying.to_dict(),
        }


@dataclass
class QualityResult:
    rows: dict[str, QualityRow]
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"rows": {k: v.to_dict() for k, v in self.rows.items()}, "config": self.config}

    def to_markdown(self) -> str:
        """Table 3.3 layout (measured values only; see :meth:`to_report` for the thesis' references)."""
        head = "| | " + " | ".join(f"{LABELS[m]} ↓" for m in QUALITY_METRICS) + " |"
        lines = [head, "|---" * (len(QUALITY_METRICS) + 1) + "|"]
        for name, row in self.rows.items():
            cells = []
            for m in QUALITY_METRICS:
                v = row.rate(m)
                cells.append("n.a." if v is None else f"{100 * v:.1f}%")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        bins = [(n, r.factuality) for n, r in self.rows.items() if r.factuality]
        if bins:
            lines += [
                "",
                "| | Factuality undefined | No factual error | Factual error |",
                "|---|---|---|---|",
            ]
            for name, b in bins:
                assert b is not None
                lines.append(
                    f"| {name} | {100 * b['undefined']:.2f}% | {100 * b['factual']:.2f}% "
                    f"| {100 * b['non_factual']:.2f}% |"
                )
        return "\n".join(lines) + "\n"

    def to_report(
        self,
        references: Mapping[str, ReferenceValue],
        reference_keys: Mapping[str, str],
        *,
        title: str = "SBP synthetic-data quality (Table 3.3)",
    ) -> Report:
        """Measured rates next to the thesis' Table 3.3 values. ``reference_keys`` maps a row name to the
        reference source of ``references.yaml`` (``200b``, ``1t_3b``, ``1t_6b`` or ``real``)."""
        report = Report(title)
        for name, row in self.rows.items():
            ref_source = reference_keys.get(name)
            for m in QUALITY_METRICS:
                measured = _measured(row, m)
                ref = None if ref_source is None else references.get(f"table3_3/{ref_source}/{m}")
                if measured is not None or ref is not None:
                    report.add(f"{name} / {LABELS[m]}", measured, ref)
        report.notes.append(
            "Duplicate@1M = fraction of documents with a near-duplicate at Jaccard >= 0.6 (DECISIONS "
            "D-SBP-6); Repetition, Pair-irrelevance and Pair-copying use designed judge prompts (D-SBP-3)."
        )
        return report


def _measured(row: QualityRow, metric: Metric) -> Measured | None:
    if metric == "duplicate_1m":
        d = row.duplicate
        return None if d is None else Measured(100 * d.duplicate_fraction, "%", n=d.n_docs)
    r: Rate | None = getattr(row, metric)
    if r is None or r.rate is None:
        return None
    assert r.ci_low is not None and r.ci_high is not None
    return Measured(100 * r.rate, "%", ci=(100 * r.ci_low, 100 * r.ci_high), n=r.n)


# --------------------------------------------------------------------------- judge plan
@dataclass(frozen=True)
class _Task:
    source: str
    metric: Metric
    prompt: str
    items: list[dict[str, str]]
    parse: Callable[[str], Any]


def _plan(
    cfg: QualityConfig, sources: Mapping[str, tuple[Sequence[str] | None, Sequence[Pair] | None]]
) -> list[_Task]:
    tasks: list[_Task] = []
    for source, (docs, pairs) in sources.items():

        def sample(n_total: int, k: int | None, metric: str, source: str = source) -> list[int]:
            return sample_indices(n_total, k, derive_seed(cfg.seed, source, metric))

        if docs is not None:
            if "repetition" in cfg.metrics:
                idx = sample(len(docs), cfg.repetition_samples, "repetition")
                tasks.append(
                    _Task(
                        source,
                        "repetition",
                        cfg.repetition_prompt,
                        [{"document": docs[i]} for i in idx],
                        lambda t: parse_verdict(t, ("REPETITIVE", "NOT REPETITIVE")),
                    )
                )
            if "non_factual" in cfg.metrics:
                idx = sample(len(docs), cfg.non_factual_samples, "non_factual")
                tasks.append(
                    _Task(
                        source,
                        "non_factual",
                        cfg.factuality_prompt,
                        [{"document": docs[i]} for i in idx],
                        parse_factuality,
                    )
                )
        if pairs is not None:
            idx = sample(len(pairs), cfg.pair_samples, "pairs")
            items = [{"doc1": pairs[i][0], "doc2": pairs[i][1]} for i in idx]
            if "pair_irrelevance" in cfg.metrics:
                tasks.append(
                    _Task(
                        source,
                        "pair_irrelevance",
                        cfg.pair_irrelevance_prompt,
                        items,
                        lambda t: parse_verdict(t, ("RELEVANT", "IRRELEVANT")),
                    )
                )
            if "pair_copying" in cfg.metrics:
                tasks.append(
                    _Task(
                        source,
                        "pair_copying",
                        cfg.pair_copying_prompt,
                        items,
                        lambda t: parse_verdict(t, ("NEAR-DUPLICATE", "NOT NEAR-DUPLICATE")),
                    )
                )
    return tasks


_POSITIVE: dict[Metric, Callable[[Any], bool]] = {
    "repetition": lambda v: v == "REPETITIVE",
    "non_factual": lambda v: v == "non_factual",
    "pair_irrelevance": lambda v: v == "IRRELEVANT",
    "pair_copying": lambda v: v == "NEAR-DUPLICATE",
}


def _sources(
    synthetic_docs: Sequence[str] | None,
    synthetic_pairs: Sequence[Pair] | None,
    real_docs: Sequence[str] | None,
    real_pairs: Sequence[Pair] | None,
    synthetic_name: str,
    real_name: str,
) -> dict[str, tuple[Sequence[str] | None, Sequence[Pair] | None]]:
    out: dict[str, tuple[Sequence[str] | None, Sequence[Pair] | None]] = {}
    if synthetic_docs is not None or synthetic_pairs is not None:
        out[synthetic_name] = (synthetic_docs, synthetic_pairs)
    if real_docs is not None or real_pairs is not None:
        out[real_name] = (real_docs, real_pairs)
    return out


async def compute_quality(
    client: LLMClient | None,
    cfg: QualityConfig,
    *,
    synthetic_docs: Sequence[str] | None = None,
    synthetic_pairs: Sequence[Pair] | None = None,
    real_docs: Sequence[str] | None = None,
    real_pairs: Sequence[Pair] | None = None,
    synthetic_name: str = "synthetic",
    real_name: str = "real",
) -> QualityResult:
    """Table 3.3 for the synthesized data and the real reference. ``synthetic_pairs`` are (seed d1,
    synthesized d2); ``real_pairs`` are optional (Table 3.3 reports the pair metrics as n.a. for real
    data). ``client`` may be ``None`` when only Duplicate@1M is requested."""
    sources = _sources(synthetic_docs, synthetic_pairs, real_docs, real_pairs, synthetic_name, real_name)
    rows = {name: QualityRow(name) for name in sources}
    tasks = _plan(cfg, sources)
    if tasks and client is None:
        raise ValueError("an LLM client is needed for the judge metrics; pass one or restrict cfg.metrics")
    for task in tasks:
        assert client is not None
        outcomes = await run_judge(
            client, task.prompt, task.items, task.parse, cfg.judge, tag=f"sbp/quality/{task.metric}"
        )
        rate = rate_of(task.metric, outcomes, _POSITIVE[task.metric], cfg.judge)
        setattr(rows[task.source], task.metric, rate)
        if task.metric == "non_factual" and rate.n > 0:
            parsed = [o.value for o in outcomes if o.value is not None]
            rows[task.source].factuality = {
                b: sum(v == b for v in parsed) / len(parsed) for b in ("undefined", "factual", "non_factual")
            }
    if "duplicate_1m" in cfg.metrics:
        for name, (docs, _) in sources.items():
            if docs is not None:
                rows[name].duplicate = duplicate_at_1m(docs, cfg, source=name)
    return QualityResult(rows, cfg.model_dump())


def compute_quality_sync(client: LLMClient | None, cfg: QualityConfig, **kwargs: Any) -> QualityResult:
    return run_sync(compute_quality(client, cfg, **kwargs))


def estimate_quality_cost(
    cfg: QualityConfig,
    *,
    model: str,
    synthetic_docs: Sequence[str] | None = None,
    synthetic_pairs: Sequence[Pair] | None = None,
    real_docs: Sequence[str] | None = None,
    real_pairs: Sequence[Pair] | None = None,
    prices: PriceTable | None = None,
    expected_output_tokens: int | None = None,
) -> CostEstimate:
    """Judge cost of :func:`compute_quality` with the same samples (re-samples not included).
    Duplicate@1M runs locally and costs nothing."""
    sources = _sources(synthetic_docs, synthetic_pairs, real_docs, real_pairs, "synthetic", "real")
    total = CostEstimate(usd=0.0)
    for task in _plan(cfg, sources):
        total = total + estimate_judge_cost(
            task.prompt,
            task.items,
            cfg.judge,
            model=model,
            prices=prices,
            expected_output_tokens=expected_output_tokens,
        )
    return total
