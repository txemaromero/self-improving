"""Table 3.2-style comparison: baseline, Δ SBP, Δ oracle and the share of the oracle's Δ that SBP captures.

Table 3.2 (memoria.txt L2386-2406) lists, per scale, the repetition baseline's absolute value and the SBP
and oracle *deltas* against it, for three perplexities (lower is better) and six QA accuracies plus their
average (higher is better). The text then reports the share of the oracle's improvement that SBP captures
on the **average QA accuracy**: "SBP captures 2.32/5.54 =42%" (200B-scale, L2412), "0.84/1.73 =48%"
(1T-scale 3B, L2452) and "1.32/2.26 = 58%" (1T-scale 6B, L2454). :class:`ComparisonTable` computes the same
ratio for every row; only the Average-QA one has a thesis reference (the caption's "roughly 43%" and the
introduction's "up to 60%" are other roundings, DECISIONS D-SBP-11).

Metric keys follow ``references.yaml``: ``openwebtext2``, ``lambada``, ``mmlu_5shot``, ``arc_challenge``,
``arc_easy``, ``sciq``, ``winogrande``, ``triviaqa``, ``webqs``, ``average_qa``. Accuracies are in percent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from csia.core.eval import Measured, ReferenceValue, Report

PERPLEXITY_METRICS = ("openwebtext2", "lambada", "mmlu_5shot")
QA_METRICS = ("arc_challenge", "arc_easy", "sciq", "winogrande", "triviaqa", "webqs")
AVERAGE_QA = "average_qa"
LABELS = {
    "openwebtext2": "OpenWebText2",
    "lambada": "LAMBADA",
    "mmlu_5shot": "Five-shot MMLU",
    "arc_challenge": "ARC-Challenge (0-shot)",
    "arc_easy": "ARC-Easy (0-shot)",
    "sciq": "SciQ (0-shot)",
    "winogrande": "Winogrande (0-shot)",
    "triviaqa": "TriviaQA (1-shot)",
    "webqs": "WebQS (1-shot)",
    AVERAGE_QA: "Average QA accuracy",
}
#: Scale keys of references.yaml.
SCALES = ("200b", "1t_3b", "1t_6b")


def captured_percent(
    delta_sbp: float | None, delta_oracle: float | None, *, eps: float = 1e-12
) -> float | None:
    """``100 * Δ_SBP / Δ_oracle`` (e.g. 2.32/5.54 = 42%, L2412); ``None`` if undefined."""
    if delta_sbp is None or delta_oracle is None or abs(delta_oracle) < eps:
        return None
    return 100.0 * delta_sbp / delta_oracle


def average_qa(metrics: Mapping[str, float], qa_metrics: Sequence[str] = QA_METRICS) -> float | None:
    """Mean of the QA accuracies (Table 3.2's "Average QA accuracy"); ``None`` if any is missing."""
    values = [metrics.get(m) for m in qa_metrics]
    if not values or any(v is None for v in values):
        return None
    return sum(v for v in values if v is not None) / len(values)


@dataclass(frozen=True)
class ComparisonRow:
    metric: str
    label: str
    baseline: float | None
    delta_sbp: float | None
    delta_oracle: float | None
    captured_pct: float | None
    lower_is_better: bool


@dataclass
class ComparisonTable:
    rows: list[ComparisonRow]

    def row(self, metric: str) -> ComparisonRow:
        for r in self.rows:
            if r.metric == metric:
                return r
        raise KeyError(metric)

    def to_dict(self) -> dict[str, Any]:
        return {r.metric: asdict(r) for r in self.rows}

    def to_markdown(self) -> str:
        def fmt(x: float | None, signed: bool = False) -> str:
            return "—" if x is None else (f"{x:+.2f}" if signed else f"{x:.2f}")

        lines = ["| Benchmark | Baseline | Δ SBP | Δ Oracle | % of oracle Δ |", "|---|---|---|---|---|"]
        for r in self.rows:
            pct = "—" if r.captured_pct is None else f"{r.captured_pct:.0f}%"
            arrow = "↓" if r.lower_is_better else "↑"
            lines.append(
                f"| {r.label} {arrow} | {fmt(r.baseline)} | {fmt(r.delta_sbp, True)} "
                f"| {fmt(r.delta_oracle, True)} | {pct} |"
            )
        return "\n".join(lines) + "\n"


def compare_runs(
    baseline: Mapping[str, float],
    sbp: Mapping[str, float],
    oracle: Mapping[str, float],
    *,
    perplexity_metrics: Sequence[str] = PERPLEXITY_METRICS,
    qa_metrics: Sequence[str] = QA_METRICS,
) -> ComparisonTable:
    """Rows for every perplexity and QA metric present in ``baseline``, plus the Average QA accuracy
    (computed from the QA metrics when not given explicitly)."""
    runs = [dict(baseline), dict(sbp), dict(oracle)]
    for run in runs:
        if AVERAGE_QA not in run:
            avg = average_qa(run, qa_metrics)
            if avg is not None:
                run[AVERAGE_QA] = avg
    base, s, o = runs
    rows = []
    for metric in (*perplexity_metrics, *qa_metrics, AVERAGE_QA):
        if metric not in base:
            continue
        b = base[metric]
        d_s = None if metric not in s else s[metric] - b
        d_o = None if metric not in o else o[metric] - b
        rows.append(
            ComparisonRow(
                metric,
                LABELS.get(metric, metric),
                b,
                d_s,
                d_o,
                captured_percent(d_s, d_o),
                metric in perplexity_metrics,
            )
        )
    return ComparisonTable(rows)


def reference_report(
    table: ComparisonTable,
    references: Mapping[str, ReferenceValue],
    scale: str,
    *,
    title: str | None = None,
) -> Report:
    """Measured baseline / Δ SBP / Δ oracle next to Table 3.2's values for ``scale`` (``200b``, ``1t_3b``,
    ``1t_6b``), and the captured share of the Average-QA Δ next to the text's ratio."""
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    report = Report(title or f"SBP vs repetition baseline vs oracle (Table 3.2, {scale})")
    for r in table.rows:
        unit = "%" if r.metric in (*QA_METRICS, AVERAGE_QA) else ""
        delta_unit = "pp" if unit else ""
        for field_name, value, ref_suffix, u in (
            ("baseline", r.baseline, "baseline", unit),
            ("Δ SBP", r.delta_sbp, "sbp_delta", delta_unit),
            ("Δ oracle", r.delta_oracle, "oracle_delta", delta_unit),
        ):
            measured = None if value is None else Measured(value, u)
            report.add(
                f"{r.label}: {field_name}",
                measured,
                references.get(f"table3_2/{scale}/{r.metric}/{ref_suffix}"),
            )
    if any(r.metric == AVERAGE_QA for r in table.rows):
        pct = table.row(AVERAGE_QA).captured_pct
        report.add(
            "Average QA: % of the oracle Δ captured by SBP",
            None if pct is None else Measured(pct, "%"),
            references.get(f"captured/{scale}"),
        )
    report.notes.append(
        "Perplexity normalisation differs from the thesis' unknown one (DECISIONS D-SBP-7): compare deltas "
        "and shares, not absolute perplexities."
    )
    return report
